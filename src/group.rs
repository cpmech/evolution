use crate::StrError;
use crate::config::Config;
use crate::individual::Individual;
use crate::metrics::{MetricsWorkspace, tournament};
use crate::operators::{OperatorScratch, apply_clear_flt_when_zero, cx_int, diff_evol, mt_int};
use crate::problem::Problem;
use crate::rng::{fill_random_pairs, sample_unique_range, seed_group_rng};
use rand::rngs::SmallRng;
use std::marker::PhantomData;

/// Pre-allocated workspace for a single evolutionary island group.
///
/// Holds all state and scratch buffers required for evolving a subpopulation
/// across generations without dynamic heap allocations.
pub struct GroupWorkspace<A = ()> {
    /// 0-based identifier of this group.
    pub(crate) group_id: usize,
    /// Start index of this group within the global population slice.
    pub(crate) start: usize,
    /// Past-the-end index of this group within the global population slice.
    pub(crate) end: usize,
    /// Number of active parent individuals in this group (`end - start`).
    pub(crate) n_cur: usize,
    /// Number of mating pairs formed per generation (`n_cur / 2`).
    pub(crate) n_pairs: usize,
    /// Solution pool holding `n_cur` parents followed by `2 * n_pairs` trial offspring.
    pub(crate) pool: Vec<Individual>,
    /// Permutation buffer for parent selection indices (`0..n_cur`).
    pub(crate) indices: Vec<usize>,
    /// Mating pairs formed by random matching.
    pub(crate) pairs: Vec<(usize, usize)>,
    /// Scratch buffer for sampling distinct base indices when `n_pairs < 4`.
    pub(crate) base_scratch: Vec<usize>,
    /// Pre-allocated scratch buffer for inequality constraint evaluations.
    pub(crate) scratch_g: Vec<f64>,
    /// Pre-allocated scratch buffer for equality constraint evaluations.
    pub(crate) scratch_h: Vec<f64>,
    /// Workspace for group-level non-dominated sorting and crowding distances.
    pub(crate) metrics: MetricsWorkspace,
    /// Scratch buffer for discrete crossover and mutation operators.
    pub(crate) op_scratch: OperatorScratch,
    /// Group pseudo-random number generator.
    pub(crate) rng: SmallRng,
    /// Phantom data binding the problem user-data type `A`.
    _marker: PhantomData<fn(&mut A)>,
}

impl<A> GroupWorkspace<A> {
    /// Creates a new pre-allocated group workspace.
    pub(crate) fn new(
        group_id: usize,
        start: usize,
        end: usize,
        n_flt: usize,
        n_int: usize,
        nf: usize,
        ng: usize,
        nh: usize,
        nu: usize,
        base_seed: u64,
    ) -> Result<Self, StrError> {
        if start > end {
            return Err("group start index cannot exceed end index");
        }
        let n_cur = end - start;
        let n_pairs = n_cur / 2;
        let pool_len = n_cur + 2 * n_pairs;

        let mut pool = Vec::with_capacity(pool_len);
        for _ in 0..pool_len {
            pool.push(Individual::new(n_flt, n_int, nf, nu));
        }

        let indices: Vec<usize> = (0..n_cur).collect();
        let pairs = vec![(0, 0); n_pairs];
        let base_scratch = Vec::with_capacity(n_cur);
        let scratch_g = vec![0.0; ng];
        let scratch_h = vec![0.0; nh];
        let metrics = MetricsWorkspace::new(pool_len, n_flt, n_int, nf);
        let op_scratch = OperatorScratch::new(n_int);
        let rng = seed_group_rng(base_seed, 0, 0, group_id);

        Ok(Self {
            group_id,
            start,
            end,
            n_cur,
            n_pairs,
            pool,
            indices,
            pairs,
            base_scratch,
            scratch_g,
            scratch_h,
            metrics,
            op_scratch,
            rng,
            _marker: PhantomData,
        })
    }

    /// Returns the group identifier.
    pub fn group_id(&self) -> usize {
        self.group_id
    }

    /// Resets internal indices and pool state between optimization runs.
    pub(crate) fn reset(&mut self) {
        for (i, idx) in self.indices.iter_mut().enumerate() {
            *idx = i;
        }
        for pair in self.pairs.iter_mut() {
            *pair = (0, 0);
        }
        for sol in self.pool.iter_mut() {
            sol.reset();
        }
    }

    /// Evolves the subpopulation by one generation following ASOC 2017 Alg. 5.
    ///
    /// Forms random pairs, generates offspring via continuous differential evolution and
    /// discrete operators, computes group metrics, and applies 4-way niching tournaments.
    /// Returns the number of objective function evaluations performed (`2 * n_pairs`).
    pub(crate) fn evolve_one_generation(&mut self, config: &Config, prob: &Problem<'_, A>, args: &mut A) -> Result<usize, StrError> {
        let np = self.n_pairs;
        if np == 0 {
            return Ok(0);
        }

        fill_random_pairs(&mut self.indices[0..self.n_cur], &mut self.pairs[0..np], &mut self.rng);

        for k in 0..np {
            let (ia, ib) = self.pairs[k];

            let (ia0, ia1, ia2, ib0, ib1, ib2) = if np >= 4 {
                let ll = (k + 1) % np;
                let mm = (k + 2) % np;
                let nn = (k + 3) % np;
                (
                    self.pairs[ll].0,
                    self.pairs[mm].0,
                    self.pairs[nn].0,
                    self.pairs[ll].1,
                    self.pairs[mm].1,
                    self.pairs[nn].1,
                )
            } else {
                if self.n_cur < 4 {
                    return Err("group size must be at least 4 to select 3 distinct base vectors");
                }
                self.base_scratch.clear();
                sample_unique_range(0, self.n_cur - 1, 3, &mut self.base_scratch, &mut self.rng);
                let a0 = if self.base_scratch[0] >= ia {
                    self.base_scratch[0] + 1
                } else {
                    self.base_scratch[0]
                };
                let a1 = if self.base_scratch[1] >= ia {
                    self.base_scratch[1] + 1
                } else {
                    self.base_scratch[1]
                };
                let a2 = if self.base_scratch[2] >= ia {
                    self.base_scratch[2] + 1
                } else {
                    self.base_scratch[2]
                };

                self.base_scratch.clear();
                sample_unique_range(0, self.n_cur - 1, 3, &mut self.base_scratch, &mut self.rng);
                let b0 = if self.base_scratch[0] >= ib {
                    self.base_scratch[0] + 1
                } else {
                    self.base_scratch[0]
                };
                let b1 = if self.base_scratch[1] >= ib {
                    self.base_scratch[1] + 1
                } else {
                    self.base_scratch[1]
                };
                let b2 = if self.base_scratch[2] >= ib {
                    self.base_scratch[2] + 1
                } else {
                    self.base_scratch[2]
                };

                (a0, a1, a2, b0, b1, b2)
            };

            let (parents, trials) = self.pool.split_at_mut(self.n_cur);
            let (left, right) = trials.split_at_mut(2 * k + 1);
            let a_trial = &mut left[2 * k];
            let b_trial = &mut right[0];

            if prob.n_flt() > 0 {
                diff_evol(
                    &mut a_trial.flt,
                    parents[ia].flt(),
                    parents[ia0].flt(),
                    parents[ia1].flt(),
                    parents[ia2].flt(),
                    prob.flt_min(),
                    prob.flt_max(),
                    prob.del_flt(),
                    config.c_de,
                    config.norm_flt,
                    &mut self.rng,
                );
                diff_evol(
                    &mut b_trial.flt,
                    parents[ib].flt(),
                    parents[ib0].flt(),
                    parents[ib1].flt(),
                    parents[ib2].flt(),
                    prob.flt_min(),
                    prob.flt_max(),
                    prob.del_flt(),
                    config.c_de,
                    config.norm_flt,
                    &mut self.rng,
                );
            }

            if prob.n_int() > 0 {
                cx_int(
                    &mut a_trial.int,
                    &mut b_trial.int,
                    parents[ia].int(),
                    parents[ib].int(),
                    config.cx_int,
                    config.int_pc,
                    &mut self.op_scratch,
                    &mut self.rng,
                );
                mt_int(
                    &mut a_trial.int,
                    config.mt_int,
                    config.int_pm,
                    config.int_n_changes,
                    prob.int_min(),
                    prob.int_max(),
                    &mut self.op_scratch,
                    &mut self.rng,
                );
                mt_int(
                    &mut b_trial.int,
                    config.mt_int,
                    config.int_pm,
                    config.int_n_changes,
                    prob.int_min(),
                    prob.int_max(),
                    &mut self.op_scratch,
                    &mut self.rng,
                );
            }

            if config.bin_int && config.clear_flt_when_zero {
                apply_clear_flt_when_zero(&mut a_trial.flt, &a_trial.int);
                apply_clear_flt_when_zero(&mut b_trial.flt, &b_trial.int);
            }

            prob.evaluate(
                &mut a_trial.ova,
                &mut a_trial.oor,
                &mut self.scratch_g,
                &mut self.scratch_h,
                &a_trial.flt,
                &a_trial.int,
                config.eps_h,
                args,
            )?;

            prob.evaluate(
                &mut b_trial.ova,
                &mut b_trial.oor,
                &mut self.scratch_g,
                &mut self.scratch_h,
                &b_trial.flt,
                &b_trial.int,
                config.eps_h,
                args,
            )?;
        }

        let active_len = self.n_cur + 2 * np;
        self.metrics.compute(&mut self.pool[..active_len], prob.nf())?;

        for k in 0..np {
            let (ia, ib) = self.pairs[k];
            let (parents, trials) = self.pool[..active_len].split_at_mut(self.n_cur);
            let (pa, pb) = disjoint_pair_mut(parents, ia, ib)?;
            let a_trial = &trials[2 * k];
            let b_trial = &trials[2 * k + 1];
            tournament(pa, pb, a_trial, b_trial, &self.metrics, prob.nf(), &mut self.rng);
        }

        Ok(2 * np)
    }
}

/// Returns mutable references to two disjoint elements in a slice.
pub(crate) fn disjoint_pair_mut(slice: &mut [Individual], ia: usize, ib: usize) -> Result<(&mut Individual, &mut Individual), StrError> {
    if ia == ib {
        return Err("cannot borrow identical indices simultaneously");
    }
    if ia >= slice.len() || ib >= slice.len() {
        return Err("index out of bounds");
    }
    if ia < ib {
        let (left, right) = slice.split_at_mut(ib);
        Ok((&mut left[ia], &mut right[0]))
    } else {
        let (left, right) = slice.split_at_mut(ia);
        Ok((&mut right[0], &mut left[ib]))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_disjoint_pair_mut() {
        let mut sols = vec![Individual::new(1, 0, 1, 0), Individual::new(1, 0, 1, 0), Individual::new(1, 0, 1, 0)];
        sols[0].flt_mut()[0] = 10.0;
        sols[1].flt_mut()[0] = 20.0;
        sols[2].flt_mut()[0] = 30.0;

        assert!(disjoint_pair_mut(&mut sols, 1, 1).is_err());
        assert!(disjoint_pair_mut(&mut sols, 0, 5).is_err());
        assert!(disjoint_pair_mut(&mut sols, 5, 0).is_err());

        let (a0, a2) = disjoint_pair_mut(&mut sols, 0, 2).unwrap();
        assert_eq!(a0.flt()[0], 10.0);
        assert_eq!(a2.flt()[0], 30.0);
        a0.flt_mut()[0] = 11.0;
        a2.flt_mut()[0] = 33.0;

        let (b2, b1) = disjoint_pair_mut(&mut sols, 2, 1).unwrap();
        assert_eq!(b2.flt()[0], 33.0);
        assert_eq!(b1.flt()[0], 20.0);
    }

    #[test]
    fn test_group_workspace_edge_cases() {
        assert!(GroupWorkspace::<()>::new(0, 10, 5, 1, 0, 1, 0, 0, 0, 42).is_err());
        let grp = GroupWorkspace::<()>::new(3, 0, 10, 1, 0, 1, 0, 0, 0, 42).unwrap();
        assert_eq!(grp.group_id(), 3);

        let mut small_grp = GroupWorkspace::<()>::new(0, 0, 2, 1, 0, 1, 0, 0, 0, 42).unwrap();
        let prob = Problem::new_continuous(&[0.0], &[1.0], 1, 0, 0, |f, _, _, x, _: &mut ()| {
            f[0] = x[0];
            Ok(())
        })
        .unwrap();
        let cfg = Config::default();
        let mut args = ();
        assert!(small_grp.evolve_one_generation(&cfg, &prob, &mut args).is_err());
    }
}
