use crate::StrError;
use crate::individual::{INF_DISTANCE, Individual, compare_solutions, fight, genotype_distance};
use rand::rngs::SmallRng;

/// Workspace holding pre-allocated buffers for non-dominated sorting, crowding, and neighbor metrics.
pub struct MetricsWorkspace {
    cap: usize,
    o_min: Vec<f64>,
    o_max: Vec<f64>,
    f_min: Vec<f64>,
    f_max: Vec<f64>,
    i_min: Vec<i64>,
    i_max: Vec<i64>,
    n_wins: Vec<usize>,
    n_losses: Vec<usize>,
    win_over: Vec<usize>,
    front_members: Vec<usize>,
    front_offsets: Vec<usize>,
    sort_scratch: Vec<usize>,
    n_fronts: usize,
}

impl MetricsWorkspace {
    /// Creates a new workspace pre-allocated for up to `cap` individuals.
    pub fn new(cap: usize, n_flt: usize, n_int: usize, nf: usize) -> Self {
        let cap = cap.max(1);
        Self {
            cap,
            o_min: vec![0.0; nf],
            o_max: vec![0.0; nf],
            f_min: vec![0.0; n_flt],
            f_max: vec![0.0; n_flt],
            i_min: vec![0; n_int],
            i_max: vec![0; n_int],
            n_wins: vec![0; cap],
            n_losses: vec![0; cap],
            win_over: vec![0; cap * cap],
            front_members: vec![0; cap],
            front_offsets: Vec::new(),
            sort_scratch: vec![0; cap],
            n_fronts: 0,
        }
    }

    /// Returns the minimum objective values across the evaluated population.
    pub fn o_min(&self) -> &[f64] {
        &self.o_min
    }

    /// Returns the maximum objective values across the evaluated population.
    pub fn o_max(&self) -> &[f64] {
        &self.o_max
    }

    /// Returns the minimum continuous decision variables across the population.
    pub fn f_min(&self) -> &[f64] {
        &self.f_min
    }

    /// Returns the maximum continuous decision variables across the population.
    pub fn f_max(&self) -> &[f64] {
        &self.f_max
    }

    /// Returns the minimum discrete decision variables across the population.
    pub fn i_min(&self) -> &[i64] {
        &self.i_min
    }

    /// Returns the maximum discrete decision variables across the population.
    pub fn i_max(&self) -> &[i64] {
        &self.i_max
    }

    /// Returns the number of non-dominated Pareto fronts.
    pub fn n_fronts(&self) -> usize {
        self.n_fronts
    }

    /// Returns the slice of individual indices belonging to front `rank`.
    pub fn front_indices(&self, rank: usize) -> &[usize] {
        if rank < self.n_fronts && rank + 1 < self.front_offsets.len() {
            let start = self.front_offsets[rank];
            let end = self.front_offsets[rank + 1];
            if start <= end && end <= self.front_members.len() {
                &self.front_members[start..end]
            } else {
                &[]
            }
        } else {
            &[]
        }
    }

    /// Computes non-dominated fronts, product crowding distance, and nearest neighbor distances for `sols`.
    ///
    /// Resizes internal buffers only if `sols.len() > self.cap`.
    pub fn compute(&mut self, sols: &mut [Individual], nf: usize) -> Result<usize, StrError> {
        let n = sols.len();
        if n == 0 {
            self.n_fronts = 0;
            self.front_offsets.clear();
            return Ok(0);
        }

        // 1. Resize buffers if necessary
        if n > self.cap {
            self.cap = n;
            self.n_wins.resize(n, 0);
            self.n_losses.resize(n, 0);
            self.win_over.resize(n * n, 0);
            self.front_members.resize(n, 0);
            self.sort_scratch.resize(n, 0);
        }

        let n_flt = sols[0].flt.len();
        let n_int = sols[0].int.len();
        if self.o_min.len() < nf {
            self.o_min.resize(nf, 0.0);
            self.o_max.resize(nf, 0.0);
        }
        if self.f_min.len() < n_flt {
            self.f_min.resize(n_flt, 0.0);
            self.f_max.resize(n_flt, 0.0);
        }
        if self.i_min.len() < n_int {
            self.i_min.resize(n_int, 0);
            self.i_max.resize(n_int, 0);
        }

        // 2. Reset individual state and check for NaNs
        for sol in sols.iter_mut() {
            sol.front_id = 0;
            sol.dist_crowd = 0.0;
            sol.dist_neigh = INF_DISTANCE;
            for &v in &sol.ova {
                if v.is_nan() {
                    return Err("NaN detected in objective or constraint values");
                }
            }
            for &u in &sol.oor {
                if u.is_nan() {
                    return Err("NaN detected in objective or constraint values");
                }
            }
        }

        // 3. Compute o_min, o_max, f_min, f_max, i_min, i_max
        for j in 0..nf {
            let v = if j < sols[0].ova.len() { sols[0].ova[j] } else { 0.0 };
            self.o_min[j] = v;
            self.o_max[j] = v;
        }
        for j in 0..n_flt {
            self.f_min[j] = sols[0].flt[j];
            self.f_max[j] = sols[0].flt[j];
        }
        for j in 0..n_int {
            self.i_min[j] = sols[0].int[j];
            self.i_max[j] = sols[0].int[j];
        }

        for sol in &sols[1..] {
            for j in 0..nf {
                if j < sol.ova.len() {
                    let val = sol.ova[j];
                    if val < self.o_min[j] {
                        self.o_min[j] = val;
                    }
                    if val > self.o_max[j] {
                        self.o_max[j] = val;
                    }
                }
            }
            for j in 0..n_flt {
                if j < sol.flt.len() {
                    let val = sol.flt[j];
                    if val < self.f_min[j] {
                        self.f_min[j] = val;
                    }
                    if val > self.f_max[j] {
                        self.f_max[j] = val;
                    }
                }
            }
            for j in 0..n_int {
                if j < sol.int.len() {
                    let val = sol.int[j];
                    if val < self.i_min[j] {
                        self.i_min[j] = val;
                    }
                    if val > self.i_max[j] {
                        self.i_max[j] = val;
                    }
                }
            }
        }

        // 4. Compute pairwise genotype distance and update dist_neigh
        for i in 0..n {
            for j in (i + 1)..n {
                let d = genotype_distance(
                    &sols[i],
                    &sols[j],
                    &self.f_min[..n_flt],
                    &self.f_max[..n_flt],
                    &self.i_min[..n_int],
                    &self.i_max[..n_int],
                );
                if d < sols[i].dist_neigh {
                    sols[i].dist_neigh = d;
                }
                if d < sols[j].dist_neigh {
                    sols[j].dist_neigh = d;
                }
            }
        }

        // 5. Handle single objective case (nf < 2)
        if nf < 2 {
            for sol in sols.iter_mut() {
                sol.front_id = if sol.is_feasible() { 0 } else { 1 };
            }
            self.n_fronts = 1;
            self.front_offsets.clear();
            self.front_offsets.push(0);
            self.front_offsets.push(n);
            for i in 0..n {
                self.front_members[i] = i;
            }
            return Ok(1);
        }

        // 6. Non-dominated sorting for multi-objective problems (nf >= 2, ASOC 2017 Alg. 2)
        self.n_wins[..n].fill(0);
        self.n_losses[..n].fill(0);

        let cap = self.cap;
        for a in 0..n {
            for b in (a + 1)..n {
                let (a_dom, b_dom) = compare_solutions(&sols[a], &sols[b]);
                if a_dom {
                    let k = self.n_wins[a];
                    self.win_over[a * cap + k] = b;
                    self.n_wins[a] += 1;
                    self.n_losses[b] += 1;
                } else if b_dom {
                    let k = self.n_wins[b];
                    self.win_over[b * cap + k] = a;
                    self.n_wins[b] += 1;
                    self.n_losses[a] += 1;
                }
            }
        }

        self.front_offsets.clear();
        self.front_offsets.push(0);

        let mut member_count = 0;
        for a in 0..n {
            if self.n_losses[a] == 0 {
                sols[a].front_id = 0;
                self.front_members[member_count] = a;
                member_count += 1;
            }
        }
        self.front_offsets.push(member_count);

        let mut r = 0;
        while self.front_offsets[r] < self.front_offsets[r + 1] && member_count < n {
            let start = self.front_offsets[r];
            let end = self.front_offsets[r + 1];
            let next_r = r + 1;
            let mut added = 0;
            for idx in start..end {
                let a = self.front_members[idx];
                let w_count = self.n_wins[a];
                for k in 0..w_count {
                    let b = self.win_over[a * cap + k];
                    self.n_losses[b] = self.n_losses[b].saturating_sub(1);
                    if self.n_losses[b] == 0 {
                        sols[b].front_id = next_r;
                        self.front_members[member_count] = b;
                        member_count += 1;
                        added += 1;
                    }
                }
            }
            if added == 0 {
                break;
            }
            self.front_offsets.push(member_count);
            r += 1;
        }
        self.n_fronts = self.front_offsets.len() - 1;

        // 7. Product crowding distance (ASOC 2017 Alg. 3)
        for front_r in 0..self.n_fronts {
            let start = self.front_offsets[front_r];
            let end = self.front_offsets[front_r + 1];
            let len = end - start;
            if len == 0 {
                continue;
            }
            if len == 1 {
                let idx = self.front_members[start];
                sols[idx].dist_crowd = -1.0;
            } else {
                for k in 0..len {
                    self.sort_scratch[k] = self.front_members[start + k];
                }
                for j in 0..nf {
                    let scratch = &mut self.sort_scratch[0..len];
                    scratch.sort_by(|&a, &b| sols[a].ova[j].total_cmp(&sols[b].ova[j]));
                    let delta = self.o_max[j] - self.o_min[j] + 1.0e-15;
                    sols[scratch[0]].dist_crowd = INF_DISTANCE;
                    sols[scratch[len - 1]].dist_crowd = INF_DISTANCE;
                    for k in 1..(len - 1) {
                        let cur = scratch[k];
                        let prev = scratch[k - 1];
                        let next = scratch[k + 1];
                        if sols[cur].dist_crowd < INF_DISTANCE {
                            let prod = ((sols[cur].ova[j] - sols[prev].ova[j]) / delta) * ((sols[next].ova[j] - sols[cur].ova[j]) / delta);
                            sols[cur].dist_crowd += prod;
                        }
                    }
                }
            }
        }

        Ok(self.n_fronts)
    }
}

/// Performs tournament selection between two parent solutions and two trial solutions (ASOC 2017 Alg. 6).
#[allow(dead_code)]
pub(crate) fn tournament(
    aa: &mut Individual,
    bb: &mut Individual,
    a_trial: &Individual,
    b_trial: &Individual,
    metrics: &MetricsWorkspace,
    nf: usize,
    rng: &mut SmallRng,
) {
    let f_min = metrics.f_min();
    let f_max = metrics.f_max();
    let i_min = metrics.i_min();
    let i_max = metrics.i_max();

    let d_aa = genotype_distance(aa, a_trial, f_min, f_max, i_min, i_max);
    let d_ab = genotype_distance(aa, b_trial, f_min, f_max, i_min, i_max);
    let d_ba = genotype_distance(bb, a_trial, f_min, f_max, i_min, i_max);
    let d_bb = genotype_distance(bb, b_trial, f_min, f_max, i_min, i_max);

    if d_aa + d_bb < d_ab + d_ba {
        if !fight(aa, a_trial, nf, rng) {
            aa.copy_essential_from(a_trial);
        }
        if !fight(bb, b_trial, nf, rng) {
            bb.copy_essential_from(b_trial);
        }
    } else {
        if !fight(aa, b_trial, nf, rng) {
            aa.copy_essential_from(b_trial);
        }
        if !fight(bb, a_trial, nf, rng) {
            bb.copy_essential_from(a_trial);
        }
    }
}

/// Calculates the Inverted Generational Distance (IGD) metric between feasible solutions and a reference Pareto front.
///
/// Computes the average minimum Euclidean distance from each reference point in `f_star` to the nearest
/// feasible individual in `sols`, measured strictly in objective space (`sol.ova`).
pub fn calc_igd(sols: &[Individual], f_star: &[Vec<f64>]) -> Result<f64, StrError> {
    if f_star.is_empty() {
        return Err("reference Pareto front is empty");
    }
    let dim = f_star[0].len();
    if dim == 0 {
        return Err("reference point dimension must be greater than zero");
    }
    for pt in f_star {
        if pt.len() != dim {
            return Err("inconsistent reference point dimensions");
        }
    }
    for sol in sols {
        if dim > sol.ova.len() {
            return Err("reference point dimension exceeds individual objective count");
        }
    }

    let feasible: Vec<&Individual> = sols.iter().filter(|s| s.is_feasible()).collect();
    if feasible.is_empty() {
        return Ok(INF_DISTANCE);
    }

    let mut sum_dist = 0.0;
    for pt in f_star {
        let mut min_d2 = f64::INFINITY;
        for sol in &feasible {
            let mut d2 = 0.0;
            for j in 0..dim {
                let diff = pt[j] - sol.ova[j];
                d2 += diff * diff;
            }
            if d2 < min_d2 {
                min_d2 = d2;
            }
        }
        sum_dist += min_d2.sqrt();
    }

    Ok(sum_dist / (f_star.len() as f64))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::rng::seed_group_rng;

    fn parse_reference_file(data: &str) -> Vec<Vec<f64>> {
        data.lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.split_whitespace().map(|val| val.parse::<f64>().expect("valid float")).collect())
                }
            })
            .collect()
    }

    #[test]
    fn test_golden_uf1_igd_oracle() {
        let uf1_data = include_str!("../data/UF1.dat");
        let moead_data = include_str!("../data/MOEAD-CEC09_PF_UF1_01.dat");

        let f_star = parse_reference_file(uf1_data);
        assert_eq!(f_star.len(), 1000);
        assert_eq!(f_star[0].len(), 2);

        // 1. Create uf1_sols from reference data
        let mut uf1_sols: Vec<Individual> = Vec::with_capacity(f_star.len());
        for pt in &f_star {
            let mut ind = Individual::new(2, 0, 2, 0);
            ind.ova_mut().copy_from_slice(pt);
            uf1_sols.push(ind);
        }

        let igd_exact = calc_igd(&uf1_sols, &f_star).unwrap();
        assert!(igd_exact.abs() < 1e-15, "calc_igd(&uf1_sols, &f_star) was {}, expected 0.0", igd_exact);

        // 2. Create moead_sols from MOEAD file
        let moead_pts = parse_reference_file(moead_data);
        assert_eq!(moead_pts.len(), 600);
        assert_eq!(moead_pts[0].len(), 2);

        let mut moead_sols: Vec<Individual> = Vec::with_capacity(moead_pts.len());
        for pt in &moead_pts {
            let mut ind = Individual::new(2, 0, 2, 0);
            // Verify that completely arbitrary flt coordinates do not affect ova IGD!
            ind.flt_mut().copy_from_slice(&[-999.0, 999.0]);
            ind.ova_mut().copy_from_slice(pt);
            moead_sols.push(ind);
        }

        let igd_moead = calc_igd(&moead_sols, &f_star).unwrap();
        let expected = 1.5019007244180080e-03;
        assert!(
            (igd_moead - expected).abs() < 1e-15,
            "calc_igd(&moead_sols, &f_star) was {:.16e}, expected {:.16e}",
            igd_moead,
            expected
        );
    }

    #[test]
    fn test_calc_igd_edge_cases() {
        let f_star = vec![vec![1.0, 2.0], vec![2.0, 1.0]];

        // Empty f_star
        assert_eq!(calc_igd(&[], &[]).unwrap_err(), "reference Pareto front is empty");

        // Empty point dimension
        let bad_star = vec![vec![]];
        assert_eq!(
            calc_igd(&[], &bad_star).unwrap_err(),
            "reference point dimension must be greater than zero"
        );

        // Inconsistent point dimensions
        let inc_star = vec![vec![1.0, 2.0], vec![3.0]];
        assert_eq!(calc_igd(&[], &inc_star).unwrap_err(), "inconsistent reference point dimensions");

        // Infeasible only solutions
        let mut ind_infeasible = Individual::new(0, 0, 2, 1);
        ind_infeasible.oor_mut()[0] = 1.0;
        let igd_infeasible = calc_igd(&[ind_infeasible], &f_star).unwrap();
        assert_eq!(igd_infeasible, INF_DISTANCE);

        // Dimension mismatch between ref and sols
        let ind_1d = Individual::new(0, 0, 1, 0);
        assert_eq!(
            calc_igd(&[ind_1d], &f_star).unwrap_err(),
            "reference point dimension exceeds individual objective count"
        );
    }

    #[test]
    fn test_metrics_workspace_compute_single_objective() {
        let mut ws = MetricsWorkspace::new(4, 2, 0, 1);
        assert_eq!(ws.compute(&mut [], 1).unwrap(), 0);

        let mut ind0 = Individual::new(2, 0, 1, 0);
        ind0.ova_mut()[0] = 2.0;
        ind0.flt_mut().copy_from_slice(&[0.0, 1.0]);

        let mut ind1 = Individual::new(2, 0, 1, 1);
        ind1.ova_mut()[0] = 1.0;
        ind1.flt_mut().copy_from_slice(&[1.0, 2.0]);
        ind1.oor_mut()[0] = 0.5; // Infeasible

        let mut sols = vec![ind0, ind1];
        let n_fronts = ws.compute(&mut sols, 1).unwrap();
        assert_eq!(n_fronts, 1);
        assert_eq!(ws.n_fronts(), 1);
        assert_eq!(sols[0].front_id(), 0); // Feasible
        assert_eq!(sols[1].front_id(), 1); // Infeasible
        assert!(sols[0].dist_neigh() < INF_DISTANCE);
        assert_eq!(sols[0].dist_neigh(), sols[1].dist_neigh());
        assert_eq!(ws.front_indices(0), &[0, 1]);
        assert!(ws.front_indices(1).is_empty());
    }

    #[test]
    fn test_metrics_workspace_compute_multi_objective() {
        let mut ws = MetricsWorkspace::new(1, 1, 0, 2);

        let mut ind0 = Individual::new(1, 0, 2, 0);
        ind0.ova_mut().copy_from_slice(&[1.0, 5.0]);
        ind0.flt_mut()[0] = 0.0;

        let mut ind1 = Individual::new(1, 0, 2, 0);
        ind1.ova_mut().copy_from_slice(&[2.0, 4.0]);
        ind1.flt_mut()[0] = 1.0;

        let mut ind2 = Individual::new(1, 0, 2, 0);
        ind2.ova_mut().copy_from_slice(&[3.0, 3.0]);
        ind2.flt_mut()[0] = 2.0;

        let mut ind3 = Individual::new(1, 0, 2, 0);
        ind3.ova_mut().copy_from_slice(&[5.0, 5.0]); // Dominated by all above
        ind3.flt_mut()[0] = 3.0;

        let mut sols = vec![ind0, ind1, ind2, ind3];
        // Automatic resizing occurs since cap was 1 and n is 4
        let n_fronts = ws.compute(&mut sols, 2).unwrap();
        assert_eq!(n_fronts, 2);
        assert_eq!(ws.n_fronts(), 2);

        // ind0, ind1, ind2 should be front 0
        assert_eq!(sols[0].front_id(), 0);
        assert_eq!(sols[1].front_id(), 0);
        assert_eq!(sols[2].front_id(), 0);
        // ind3 should be front 1
        assert_eq!(sols[3].front_id(), 1);

        // Crowding distance: boundary solutions must be INF_DISTANCE
        assert_eq!(sols[0].dist_crowd(), INF_DISTANCE);
        assert_eq!(sols[2].dist_crowd(), INF_DISTANCE);
        assert!(sols[1].dist_crowd() > 0.0 && sols[1].dist_crowd() < INF_DISTANCE);

        // Single solution front crowding distance is -1.0
        assert_eq!(sols[3].dist_crowd(), -1.0);

        assert_eq!(ws.front_indices(0).len(), 3);
        assert_eq!(ws.front_indices(1).len(), 1);
        assert!(ws.front_indices(2).is_empty());
    }

    #[test]
    fn test_metrics_workspace_nan_detection() {
        let mut ws = MetricsWorkspace::new(2, 1, 0, 2);
        let mut ind = Individual::new(1, 0, 2, 0);
        ind.ova_mut()[0] = f64::NAN;
        assert_eq!(ws.compute(&mut [ind], 2).unwrap_err(), "NaN detected in objective or constraint values");

        let mut ind2 = Individual::new(1, 0, 2, 1);
        ind2.oor_mut()[0] = f64::NAN;
        assert_eq!(ws.compute(&mut [ind2], 2).unwrap_err(), "NaN detected in objective or constraint values");
    }

    #[test]
    fn test_tournament_selection() {
        let mut rng = seed_group_rng(42, 0, 0, 0);
        let mut ws = MetricsWorkspace::new(2, 2, 0, 2);

        let mut aa = Individual::new(2, 0, 2, 0);
        aa.ova_mut().copy_from_slice(&[5.0, 5.0]);
        aa.flt_mut().copy_from_slice(&[0.0, 0.0]);

        let mut bb = Individual::new(2, 0, 2, 0);
        bb.ova_mut().copy_from_slice(&[6.0, 6.0]);
        bb.flt_mut().copy_from_slice(&[10.0, 10.0]);

        let mut a_trial = Individual::new(2, 0, 2, 0);
        a_trial.ova_mut().copy_from_slice(&[1.0, 1.0]);
        a_trial.flt_mut().copy_from_slice(&[0.1, 0.1]);

        let mut b_trial = Individual::new(2, 0, 2, 0);
        b_trial.ova_mut().copy_from_slice(&[2.0, 2.0]);
        b_trial.flt_mut().copy_from_slice(&[9.9, 9.9]);

        let mut pop = vec![aa.clone(), bb.clone()];
        ws.compute(&mut pop, 2).unwrap();

        tournament(&mut aa, &mut bb, &a_trial, &b_trial, &ws, 2, &mut rng);

        // a_trial dominates aa and is close to aa -> aa should be replaced by a_trial
        assert_eq!(aa.ova(), &[1.0, 1.0]);
        // b_trial dominates bb and is close to bb -> bb should be replaced by b_trial
        assert_eq!(bb.ova(), &[2.0, 2.0]);

        // Branch 2: a_trial close to bb, b_trial close to aa
        let mut aa2 = Individual::new(2, 0, 2, 0);
        aa2.ova_mut().copy_from_slice(&[5.0, 5.0]);
        aa2.flt_mut().copy_from_slice(&[0.0, 0.0]);

        let mut bb2 = Individual::new(2, 0, 2, 0);
        bb2.ova_mut().copy_from_slice(&[6.0, 6.0]);
        bb2.flt_mut().copy_from_slice(&[10.0, 10.0]);

        // Cross trials
        let mut a_cross = Individual::new(2, 0, 2, 0);
        a_cross.ova_mut().copy_from_slice(&[1.5, 1.5]);
        a_cross.flt_mut().copy_from_slice(&[9.8, 9.8]); // close to bb

        let mut b_cross = Individual::new(2, 0, 2, 0);
        b_cross.ova_mut().copy_from_slice(&[1.2, 1.2]);
        b_cross.flt_mut().copy_from_slice(&[0.2, 0.2]); // close to aa

        tournament(&mut aa2, &mut bb2, &a_cross, &b_cross, &ws, 2, &mut rng);
        // aa2 fights b_cross and loses
        assert_eq!(aa2.ova(), &[1.2, 1.2]);
        // bb2 fights a_cross and loses
        assert_eq!(bb2.ova(), &[1.5, 1.5]);

        // Test getters on ws
        assert_eq!(ws.f_min().len(), 2);
        assert_eq!(ws.f_max().len(), 2);
        assert_eq!(ws.i_min().len(), 0);
        assert_eq!(ws.i_max().len(), 0);
        assert_eq!(ws.o_min().len(), 2);
        assert_eq!(ws.o_max().len(), 2);
    }

    #[test]
    fn test_metrics_workspace_grow_and_empty_front() {
        let mut mw = MetricsWorkspace::new(2, 1, 0, 1);
        let mut sols = vec![Individual::new(3, 2, 2, 0), Individual::new(3, 2, 2, 0)];
        sols[0].ova_mut().copy_from_slice(&[1.0, 2.0]);
        sols[1].ova_mut().copy_from_slice(&[2.0, 1.0]);
        assert!(mw.compute(&mut sols, 2).is_ok());
        assert_eq!(mw.front_indices(99).len(), 0);
    }
}
