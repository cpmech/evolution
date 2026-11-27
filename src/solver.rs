use crate::StrError;
use crate::config::Config;
use crate::group::{GroupWorkspace, disjoint_pair_mut};
use crate::individual::{Individual, sort_solutions};
use crate::metrics::{MetricsWorkspace, tournament};
use crate::output::Output;
use crate::problem::Problem;
use crate::rng::{fill_random_pairs, rand_usize, sample_unique_range, seed_group_rng};
use crate::stats::{Instant, MultiStats, Stats};
use russell_stat::Statistics;

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use rayon::prelude::*;

/// Island-based evolutionary optimization solver.
///
/// Coordinates multi-population evolutionary search across isolated island groups,
/// orchestrating periodic migration exchanges, non-dominated sorting, and
/// zero-heap-allocation per generation.
pub struct Solver<'a, A = ()> {
    /// Evolutionary algorithm configuration.
    config: Config,
    /// Optimization problem definition.
    problem: Problem<'a, A>,
    /// Global solution population buffer.
    solutions: Vec<Individual>,
    /// Pre-allocated workspaces for each subpopulation island group.
    groups: Vec<GroupWorkspace<A>>,
    /// Global metrics workspace for population-wide Pareto ranking.
    metrics: MetricsWorkspace,
    /// Group permutation indices for random pair migration (`exc_one`).
    group_pair_indices: Vec<usize>,
    /// Migration pairs for `exc_one`.
    group_pairs: Vec<(usize, usize)>,
    /// Scratch buffer for sampling migration candidates from group `i` (`exc_tour`).
    mig_sample_i: Vec<usize>,
    /// Scratch buffer for sampling migration candidates from group `j` (`exc_tour`).
    mig_sample_j: Vec<usize>,
}

impl<'a, A> Solver<'a, A> {
    /// Creates a new `Solver` instance with pre-allocated memory structures.
    pub fn new(config: &Config, problem: Problem<'a, A>) -> Result<Self, StrError> {
        config.validate(problem.n_flt(), problem.n_int())?;

        let n_sol = config.n_sol;
        let effective_n_groups = if config.n_groups <= 1 { 1 } else { config.n_groups };

        let mut solutions = Vec::with_capacity(n_sol);
        for _ in 0..n_sol {
            solutions.push(Individual::new(problem.n_flt(), problem.n_int(), problem.nf(), problem.nu()));
        }

        let mut groups = Vec::with_capacity(effective_n_groups);
        for g in 0..effective_n_groups {
            let start = (g * n_sol) / effective_n_groups;
            let end = ((g + 1) * n_sol) / effective_n_groups;
            groups.push(GroupWorkspace::new(
                g,
                start,
                end,
                problem.n_flt(),
                problem.n_int(),
                problem.nf(),
                problem.ng(),
                problem.nh(),
                problem.nu(),
                config.seed,
            )?);
        }

        let metrics = MetricsWorkspace::new(n_sol, problem.n_flt(), problem.n_int(), problem.nf());
        let group_pair_indices = (0..effective_n_groups).collect();
        let group_pairs = vec![(0, 0); effective_n_groups / 2];
        let mig_sample_i = Vec::with_capacity(2);
        let mig_sample_j = Vec::with_capacity(2);

        Ok(Self {
            config: config.clone(),
            problem,
            solutions,
            groups,
            metrics,
            group_pair_indices,
            group_pairs,
            mig_sample_i,
            mig_sample_j,
        })
    }

    /// Initializes and evaluates the population before evolution begins.
    pub(crate) fn init_population(&mut self, base_seed: u64, trial_idx: usize, args: &mut A) -> Result<usize, StrError>
    where
        A: Clone + Send,
    {
        for sol in self.solutions.iter_mut() {
            sol.reset();
        }
        for grp in self.groups.iter_mut() {
            grp.reset();
        }
        for (i, idx) in self.group_pair_indices.iter_mut().enumerate() {
            *idx = i;
        }

        if self.config.gen_all || self.groups.len() == 1 {
            let mut init_rng = seed_group_rng(base_seed, trial_idx, 0, usize::MAX);
            crate::generators::initialize_individuals(&mut self.solutions, &self.config, &self.problem, &mut init_rng)?;

            let grp = &mut self.groups[0];
            for sol in self.solutions.iter_mut() {
                self.problem.evaluate(
                    &mut sol.ova,
                    &mut sol.oor,
                    &mut grp.scratch_g,
                    &mut grp.scratch_h,
                    &sol.flt,
                    &sol.int,
                    self.config.eps_h,
                    args,
                )?;
            }
        } else {
            let mut group_args: Vec<A> = vec![args.clone(); self.groups.len()];

            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            if self.config.parallel {
                let prob = &self.problem;
                let cfg = &self.config;
                self.groups
                    .par_iter_mut()
                    .zip(group_args.par_iter_mut())
                    .enumerate()
                    .map(|(g, (grp, g_args))| -> Result<(), StrError> {
                        grp.rng = seed_group_rng(base_seed, trial_idx, 0, g);
                        crate::generators::initialize_individuals(&mut grp.pool[0..grp.n_cur], cfg, prob, &mut grp.rng)?;
                        for sol in grp.pool[0..grp.n_cur].iter_mut() {
                            prob.evaluate(
                                &mut sol.ova,
                                &mut sol.oor,
                                &mut grp.scratch_g,
                                &mut grp.scratch_h,
                                &sol.flt,
                                &sol.int,
                                cfg.eps_h,
                                g_args,
                            )?;
                        }
                        Ok(())
                    })
                    .collect::<Result<Vec<()>, StrError>>()?;
            } else {
                init_groups_sequential(&mut self.groups, &mut group_args, &self.config, &self.problem, base_seed, trial_idx)?;
            }

            #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
            init_groups_sequential(&mut self.groups, &mut group_args, &self.config, &self.problem, base_seed, trial_idx)?;

            for grp in &self.groups {
                for (dst, src) in self.solutions[grp.start..grp.end].iter_mut().zip(&grp.pool[0..grp.n_cur]) {
                    dst.clone_from(src);
                }
            }

            if let Some(first_arg) = group_args.into_iter().next() {
                *args = first_arg;
            }
        }

        self.metrics.compute(&mut self.solutions, self.problem.nf())?;

        for grp in &mut self.groups {
            for (dst, src) in grp.pool[0..grp.n_cur].iter_mut().zip(&self.solutions[grp.start..grp.end]) {
                dst.clone_from(src);
            }
        }

        Ok(self.solutions.len())
    }

    /// Solves the optimization problem, optionally observing progression via `output`.
    pub fn solve(&mut self, args: &mut A, output: Option<&mut Output<'_>>) -> Result<Stats, StrError>
    where
        A: Clone + Send,
    {
        let base_seed = if self.config.use_system_seed {
            rand::random::<u64>()
        } else {
            self.config.seed
        };
        self.solve_trial(base_seed, 0, args, output)
    }

    /// Solves a single evolutionary run trial with deterministic seeding.
    pub(crate) fn solve_trial(
        &mut self,
        base_seed: u64,
        trial_idx: usize,
        args: &mut A,
        mut output: Option<&mut Output<'_>>,
    ) -> Result<Stats, StrError>
    where
        A: Clone + Send,
    {
        let start_time = Instant::now();

        let mut n_feval = self.init_population(base_seed, trial_idx, args)?;

        if let Some(out) = output.as_deref_mut() {
            out.step(0, &self.solutions)?;
        }

        let dt_exc = self.config.effective_dt_exc();
        let mut time = 0;
        let mut epoch_idx = 1;
        let mut group_args: Vec<A> = vec![args.clone(); self.groups.len()];

        while time < self.config.t_max {
            let t_end = (time + dt_exc).min(self.config.t_max);
            let n_steps = t_end - time;

            for (g, grp) in self.groups.iter_mut().enumerate() {
                grp.rng = seed_group_rng(base_seed, trial_idx, epoch_idx, g);
            }

            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            let fevals: usize = if self.config.parallel && self.groups.len() > 1 {
                let prob = &self.problem;
                let cfg = &self.config;
                self.groups
                    .par_iter_mut()
                    .zip(group_args.par_iter_mut())
                    .map(|(grp, g_args)| -> Result<usize, StrError> {
                        let mut grp_feval = 0;
                        for _ in 0..n_steps {
                            grp_feval += grp.evolve_one_generation(cfg, prob, g_args)?;
                        }
                        Ok(grp_feval)
                    })
                    .collect::<Result<Vec<usize>, StrError>>()?
                    .into_iter()
                    .sum()
            } else {
                evolve_groups_sequential(&mut self.groups, &mut group_args, &self.config, &self.problem, n_steps)?
            };

            #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
            let fevals: usize = evolve_groups_sequential(&mut self.groups, &mut group_args, &self.config, &self.problem, n_steps)?;

            n_feval += fevals;

            for grp in &self.groups {
                for (dst, src) in self.solutions[grp.start..grp.end].iter_mut().zip(&grp.pool[0..grp.n_cur]) {
                    dst.clone_from(src);
                }
            }

            self.metrics.compute(&mut self.solutions, self.problem.nf())?;

            if self.groups.len() > 1 {
                let mut mig_rng = seed_group_rng(base_seed, trial_idx, epoch_idx, self.groups.len() + 1);

                if self.config.exc_tour {
                    let n_groups = self.groups.len();
                    for g in 0..n_groups {
                        let next_g = (g + 1) % n_groups;
                        self.mig_sample_i.clear();
                        self.mig_sample_j.clear();
                        sample_unique_range(self.groups[g].start, self.groups[g].end, 2, &mut self.mig_sample_i, &mut mig_rng);
                        sample_unique_range(
                            self.groups[next_g].start,
                            self.groups[next_g].end,
                            2,
                            &mut self.mig_sample_j,
                            &mut mig_rng,
                        );
                        let i0 = self.mig_sample_i[0];
                        let i1 = self.mig_sample_i[1];
                        let j0 = self.mig_sample_j[0];
                        let j1 = self.mig_sample_j[1];

                        let a_trial = self.solutions[j0].clone();
                        let b_trial = self.solutions[j1].clone();
                        let (pa, pb) = disjoint_pair_mut(&mut self.solutions, i0, i1)?;
                        tournament(pa, pb, &a_trial, &b_trial, &self.metrics, self.problem.nf(), &mut mig_rng);
                    }
                }

                if self.config.exc_one {
                    fill_random_pairs(&mut self.group_pair_indices, &mut self.group_pairs, &mut mig_rng);
                    for &(gi, gj) in &self.group_pairs {
                        let n_min = self.groups[gi].n_cur.min(self.groups[gj].n_cur);
                        let k = rand_usize(n_min, &mut mig_rng);
                        self.solutions.swap(self.groups[gi].start + k, self.groups[gj].start + k);
                    }
                }

                if self.config.exc_tour || self.config.exc_one {
                    for grp in &mut self.groups {
                        for (dst, src) in grp.pool[0..grp.n_cur].iter_mut().zip(&self.solutions[grp.start..grp.end]) {
                            dst.clone_from(src);
                        }
                    }
                }
            }

            time = t_end;
            epoch_idx += 1;

            if let Some(out) = output.as_deref_mut() {
                out.step(time, &self.solutions)?;
            }
        }

        self.metrics.compute(&mut self.solutions, self.problem.nf())?;
        sort_solutions(&mut self.solutions, 0);
        self.metrics.compute(&mut self.solutions, self.problem.nf())?;

        if let Some(first_arg) = group_args.into_iter().next() {
            *args = first_arg;
        }

        let elapsed_nanos = start_time.elapsed().as_nanos();
        let n_feasible = self.solutions.iter().filter(|s| s.is_feasible()).count();
        let n_rank0_feasible = self.solutions.iter().filter(|s| s.is_feasible() && s.front_id() == 0).count();

        Ok(Stats {
            n_feval,
            n_generations: time,
            n_feasible,
            n_rank0_feasible,
            elapsed_nanos,
        })
    }

    /// Performs multiple independent optimization trials and aggregates statistical results.
    pub fn solve_many(&mut self, n_samples: usize, constant_seed: bool, args: &mut A) -> Result<MultiStats, StrError>
    where
        A: Clone + Send,
    {
        if n_samples == 0 {
            return Err("n_samples must be at least 1");
        }

        let nf = self.problem.nf();
        let base_seed = if self.config.use_system_seed {
            rand::random::<u64>()
        } else {
            self.config.seed
        };

        let mut best_ovas = vec![Vec::with_capacity(n_samples); nf];
        let mut best_of_best: Option<Individual> = None;
        let mut total_feval = 0;
        let mut total_nanos: u128 = 0;
        let mut n_feasible_runs = 0;

        for itrial in 0..n_samples {
            let trial_seed = if constant_seed { 0 } else { itrial };
            let stats = self.solve_trial(base_seed, trial_seed, args, None)?;
            total_feval += stats.n_feval;
            total_nanos += stats.elapsed_nanos;

            if let Some(best) = self.best_feasible() {
                n_feasible_runs += 1;
                for (j, &val) in best.ova().iter().enumerate() {
                    best_ovas[j].push(val);
                }
                match &best_of_best {
                    None => best_of_best = Some(best.clone()),
                    Some(cur) => {
                        if best.ova()[0] < cur.ova()[0] {
                            best_of_best = Some(best.clone());
                        }
                    }
                }
            }
        }

        let mut f_stats = Vec::with_capacity(nf);
        for j in 0..nf {
            f_stats.push(Statistics::new(&best_ovas[j]));
        }

        let total_elapsed_seconds = total_nanos as f64 / 1.0e9;
        let mean_elapsed_seconds = if n_samples > 0 { total_elapsed_seconds / n_samples as f64 } else { 0.0 };

        Ok(MultiStats {
            n_samples,
            n_feasible_runs,
            total_feval,
            mean_elapsed_seconds,
            total_elapsed_seconds,
            best_ovas,
            best_of_best,
            f_stats,
        })
    }

    /// Returns a slice of all candidate solutions in the current population.
    pub fn solutions(&self) -> &[Individual] {
        &self.solutions
    }

    /// Returns a reference to the best feasible solution, or `None` if no solutions are feasible.
    pub fn best_feasible(&self) -> Option<&Individual> {
        self.solutions.iter().find(|s| s.is_feasible())
    }

    /// Returns a vector of references to all feasible individuals on the rank-0 Pareto front.
    pub fn pareto_front(&self) -> Vec<&Individual> {
        self.solutions.iter().filter(|s| s.is_feasible() && s.front_id() == 0).collect()
    }

    /// Returns a reference to the solver configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Returns a reference to the optimization problem definition.
    pub fn problem(&self) -> &Problem<'a, A> {
        &self.problem
    }
}

fn init_groups_sequential<A>(
    groups: &mut [GroupWorkspace<A>],
    group_args: &mut [A],
    config: &Config,
    problem: &Problem<'_, A>,
    base_seed: u64,
    trial_idx: usize,
) -> Result<(), StrError> {
    for (g, (grp, g_args)) in groups.iter_mut().zip(group_args.iter_mut()).enumerate() {
        grp.rng = seed_group_rng(base_seed, trial_idx, 0, g);
        crate::generators::initialize_individuals(&mut grp.pool[0..grp.n_cur], config, problem, &mut grp.rng)?;
        for sol in grp.pool[0..grp.n_cur].iter_mut() {
            problem.evaluate(
                &mut sol.ova,
                &mut sol.oor,
                &mut grp.scratch_g,
                &mut grp.scratch_h,
                &sol.flt,
                &sol.int,
                config.eps_h,
                g_args,
            )?;
        }
    }
    Ok(())
}

fn evolve_groups_sequential<A>(
    groups: &mut [GroupWorkspace<A>],
    group_args: &mut [A],
    config: &Config,
    problem: &Problem<'_, A>,
    n_steps: usize,
) -> Result<usize, StrError> {
    let mut grp_feval = 0;
    for (grp, g_args) in groups.iter_mut().zip(group_args.iter_mut()) {
        for _ in 0..n_steps {
            grp_feval += grp.evolve_one_generation(config, problem, g_args)?;
        }
    }
    Ok(grp_feval)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::enums::{CxInt, MtInt};
    use crate::problem::NoArgs;

    #[test]
    fn test_solver_flt01_unconstrained_sin6() {
        let prob = Problem::new_continuous(&[0.0], &[1.0], 1, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
            let s = (5.0 * std::f64::consts::PI * x[0]).sin();
            f[0] = -s.powi(6);
            Ok(())
        })
        .unwrap();

        let mut cfg = Config::new();
        cfg.set_n_sol(30).set_t_max(60).set_seed(42);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();

        assert!(stats.n_feasible > 0);
        let best = solver.best_feasible().unwrap();
        assert!(best.ova()[0] <= -0.999);
    }

    #[test]
    fn test_solver_flt02_quadratic_inequalities() {
        let prob = Problem::new_continuous(&[-2.0, -2.0], &[2.0, 2.0], 1, 5, 0, |f, g, _h, x, _args: &mut NoArgs| {
            f[0] = x[0] * x[0] / 2.0 + x[1] * x[1] - x[0] * x[1] - 2.0 * x[0] - 6.0 * x[1];
            g[0] = 2.0 - x[0] - x[1];
            g[1] = 2.0 + x[0] - 2.0 * x[1];
            g[2] = 3.0 - 2.0 * x[0] - x[1];
            g[3] = x[0];
            g[4] = x[1];
            Ok(())
        })
        .unwrap();

        let mut cfg = Config::new();
        cfg.set_n_sol(40).set_t_max(100).set_seed(1234);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();

        assert!(stats.n_feasible > 0);
        let best = solver.best_feasible().unwrap();
        assert!(best.ova()[0] <= -8.15);
    }

    #[test]
    fn test_solver_flt03_circle_equality() {
        let xe = 1.0;
        let le = -0.4;
        let ys = xe - (1.0 + le) / std::f64::consts::SQRT_2;
        let y0 = 2.0 * ys + xe;

        let prob = Problem::new_continuous(&[-1.0, -1.0], &[3.0, 3.0], 1, 0, 1, move |f, _g, h, x, _args: &mut NoArgs| {
            let d2 = (x[0] - xe).powi(2) + (x[1] - xe).powi(2);
            f[0] = d2.sqrt() - 1.0;
            h[0] = x[0] + x[1] + xe - y0;
            Ok(())
        })
        .unwrap();

        let mut cfg = Config::new();
        cfg.set_n_sol(40).set_t_max(120).set_eps_h(1.0e-3).unwrap().set_seed(4321);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();

        assert!(stats.n_feasible > 0);
        let best = solver.best_feasible().unwrap();
        assert!(best.ova()[0] <= -0.38);
    }

    #[test]
    fn test_solver_mixed_binary_continuous() {
        let prob = Problem::new(
            &[0.0, 0.0],
            &[5.0, 5.0],
            &[0, 0],
            &[1, 1],
            1,
            0,
            0,
            |f, _g, _h, x, y, _args: &mut NoArgs| {
                let f_pen = 10.0 * (1 - y[0]) as f64 + 10.0 * (1 - y[1]) as f64;
                f[0] = (x[0] - 2.5).powi(2) + (x[1] - 3.5).powi(2) + f_pen;
                Ok(())
            },
        )
        .unwrap();

        let mut cfg = Config::new();
        cfg.set_n_sol(40)
            .set_t_max(80)
            .set_bin_int(true)
            .set_clear_flt_when_zero(true)
            .set_cx_int(CxInt::MultiPoint { n_cuts: 1 })
            .set_mt_int(MtInt::Binary)
            .set_seed(777);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();

        assert!(stats.n_feasible > 0);
        let best = solver.best_feasible().unwrap();
        assert_eq!(best.int(), &[1, 1]);
        assert!(best.ova()[0] < 0.05);
    }

    #[test]
    fn test_solver_permutation_tsp() {
        let n_cities = 5;
        let mut coords = Vec::with_capacity(n_cities);
        for k in 0..n_cities {
            let angle = 2.0 * std::f64::consts::PI * (k as f64) / (n_cities as f64);
            coords.push((angle.cos(), angle.sin()));
        }

        let prob = Problem::new(
            &[],
            &[],
            &[0, 0, 0, 0, 0],
            &[4, 4, 4, 4, 4],
            1,
            0,
            0,
            move |f, _g, _h, _x, y, _args: &mut NoArgs| {
                let mut tour_len = 0.0;
                for i in 0..n_cities {
                    let next_i = (i + 1) % n_cities;
                    let ci = y[i] as usize;
                    let cn = y[next_i] as usize;
                    if ci >= n_cities || cn >= n_cities {
                        return Err("invalid city index in tour");
                    }
                    let dx = coords[ci].0 - coords[cn].0;
                    let dy = coords[ci].1 - coords[cn].1;
                    tour_len += (dx * dx + dy * dy).sqrt();
                }
                f[0] = tour_len;
                Ok(())
            },
        )
        .unwrap();

        let mut cfg = Config::new();
        cfg.set_n_sol(40)
            .set_t_max(100)
            .set_cx_int(CxInt::OrderOx1)
            .set_mt_int(MtInt::DisplacementDm)
            .set_seed(999);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();

        assert!(stats.n_feasible > 0);
        let best = solver.best_feasible().unwrap();
        assert!(best.ova()[0] < 5.88);
    }

    #[test]
    fn test_solver_bit_reproducibility_parallel_vs_sequential() {
        let prob = Problem::new(
            &[-5.0, -5.0],
            &[5.0, 5.0],
            &[0, 0],
            &[10, 10],
            2,
            1,
            1,
            |f, g, h, x, y, _args: &mut NoArgs| {
                f[0] = x[0] * x[0] + x[1] * x[1] + y[0] as f64 + y[1] as f64;
                f[1] = (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2) + (10 - y[0]) as f64;
                g[0] = 5.0 - (x[0] + x[1]);
                h[0] = x[0] - x[1];
                Ok(())
            },
        )
        .unwrap();

        let mut cfg_par = Config::new();
        cfg_par
            .set_n_sol(48)
            .set_n_groups(4)
            .set_t_max(30)
            .set_dt_exc(Some(5))
            .set_seed(12345)
            .set_parallel(true)
            .set_exc_tour(true)
            .set_exc_one(true)
            .set_eps_h(0.01)
            .unwrap();

        let mut cfg_seq = cfg_par.clone();
        cfg_seq.set_parallel(false);

        let mut solver_par = Solver::new(&cfg_par, prob.clone()).unwrap();
        let mut solver_seq = Solver::new(&cfg_seq, prob).unwrap();

        let mut args_par: NoArgs = 0;
        let mut args_seq: NoArgs = 0;

        let stats_par = solver_par.solve(&mut args_par, None).unwrap();
        let stats_seq = solver_seq.solve(&mut args_seq, None).unwrap();

        assert_eq!(stats_par.n_feval, stats_seq.n_feval);
        assert_eq!(stats_par.n_feasible, stats_seq.n_feasible);
        assert_eq!(stats_par.n_rank0_feasible, stats_seq.n_rank0_feasible);

        let sols_par = solver_par.solutions();
        let sols_seq = solver_seq.solutions();
        assert_eq!(sols_par.len(), 48);
        assert_eq!(sols_seq.len(), 48);

        for (idx, (sp, ss)) in sols_par.iter().zip(sols_seq.iter()).enumerate() {
            assert_eq!(sp.flt(), ss.flt(), "mismatch in flt at individual {}", idx);
            assert_eq!(sp.int(), ss.int(), "mismatch in int at individual {}", idx);
            assert_eq!(sp.ova(), ss.ova(), "mismatch in ova at individual {}", idx);
            assert_eq!(sp.oor(), ss.oor(), "mismatch in oor at individual {}", idx);
            assert_eq!(sp.front_id(), ss.front_id(), "mismatch in front_id at individual {}", idx);
            assert_eq!(
                sp.dist_crowd().to_bits(),
                ss.dist_crowd().to_bits(),
                "mismatch in dist_crowd at individual {}",
                idx
            );
        }
    }

    #[test]
    fn test_solver_solve_many_and_histogram() {
        let prob = Problem::new_continuous(&[-5.0, -5.0], &[5.0, 5.0], 1, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
            f[0] = x[0] * x[0] + x[1] * x[1];
            Ok(())
        })
        .unwrap();

        let mut cfg = Config::new();
        cfg.set_n_sol(30).set_t_max(30).set_seed(111);

        let mut solver = Solver::new(&cfg, prob.clone()).unwrap();
        let mut args: NoArgs = 0;

        let mstats_const = solver.solve_many(3, true, &mut args).unwrap();
        assert_eq!(mstats_const.n_samples, 3);
        assert_eq!(mstats_const.n_feasible_runs, 3);
        assert_eq!(mstats_const.f_stats[0].std_dev, 0.0);

        let mstats_multi = solver.solve_many(4, false, &mut args).unwrap();
        assert_eq!(mstats_multi.n_samples, 4);
        assert_eq!(mstats_multi.n_feasible_runs, 4);
        let hist = mstats_multi.build_f_histogram(0, 3).unwrap();
        assert_eq!(hist.get_counts().len(), 3);
    }

    #[test]
    fn test_solver_output_and_small_groups_and_system_seed() {
        let prob = Problem::new_continuous(&[-2.0, -2.0], &[2.0, 2.0], 1, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
            f[0] = x[0] * x[0] + x[1] * x[1];
            Ok(())
        })
        .unwrap();

        // Small group: n_sol = 10, n_groups = 2 => n_cur = 5 (odd, np = 2 < 4 pairs fallback!)
        let mut cfg = Config::new();
        cfg.set_n_sol(10)
            .set_n_groups(2)
            .set_t_max(10)
            .set_dt_exc(Some(5))
            .set_gen_all(false)
            .set_use_system_seed(true);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut out = Output::new();
        out.set_recording(true);

        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, Some(&mut out)).unwrap();

        assert!(stats.n_feasible > 0);
        assert_eq!(out.generations(), &[0, 5, 10]);
        assert_eq!(out.best_f0().len(), 3);
        assert_eq!(out.n_feasible().len(), 3);

        assert_eq!(solver.config().n_sol(), 10);
        assert_eq!(solver.problem().nf(), 1);
        assert!(!solver.pareto_front().is_empty());
    }

    #[test]
    fn test_solver_gen_all_and_solve_many_errors() {
        let prob = Problem::new_continuous(&[-2.0, -2.0], &[2.0, 2.0], 1, 0, 0, |f, _, _, x, _: &mut NoArgs| {
            f[0] = x[0] * x[0] + x[1] * x[1];
            Ok(())
        })
        .unwrap();

        let mut cfg = Config::new();
        cfg.set_n_sol(20).set_t_max(5).set_gen_all(true);
        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();
        assert!(stats.n_feasible > 0);

        assert!(solver.solve_many(0, false, &mut args).is_err());

        cfg.set_use_system_seed(true);
        let mut solver_sys = Solver::new(&cfg, solver.problem().clone()).unwrap();
        assert!(solver_sys.solve_many(2, false, &mut args).is_ok());
    }
}
