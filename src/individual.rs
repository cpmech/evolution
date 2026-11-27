use crate::rng::flip_coin;
use rand::rngs::SmallRng;
use serde::{Deserialize, Serialize};

/// Conceptual infinity value used for uninitialized or boundary distances.
pub const INF_DISTANCE: f64 = 1.0e30;

/// Represents a candidate solution in the evolutionary optimization algorithm.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Individual {
    /// Continuous decision variables.
    pub(crate) flt: Vec<f64>,
    /// Discrete/integer decision variables.
    pub(crate) int: Vec<i64>,
    /// Objective function values.
    pub(crate) ova: Vec<f64>,
    /// Out-of-range constraint violation values.
    pub(crate) oor: Vec<f64>,
    /// Pareto front rank (0-based, where 0 is the non-dominated front).
    pub(crate) front_id: usize,
    /// Crowding distance in objective space.
    pub(crate) dist_crowd: f64,
    /// Genotype distance to nearest neighbor in decision space.
    pub(crate) dist_neigh: f64,
}

impl Individual {
    /// Creates a new individual with the given vector dimensions.
    ///
    /// Initializes decision variables, objectives, and constraints to zero,
    /// front rank to 0, crowding distance to 0.0, and neighbor distance to `INF_DISTANCE`.
    pub fn new(n_flt: usize, n_int: usize, nf: usize, nu: usize) -> Self {
        Self {
            flt: vec![0.0; n_flt],
            int: vec![0; n_int],
            ova: vec![0.0; nf],
            oor: vec![0.0; nu],
            front_id: 0,
            dist_crowd: 0.0,
            dist_neigh: INF_DISTANCE,
        }
    }

    /// Resets all values: zeroes arrays, resets front rank to 0, crowding distance to 0.0, and neighbor distance to `INF_DISTANCE`.
    pub fn reset(&mut self) {
        self.flt.fill(0.0);
        self.int.fill(0);
        self.ova.fill(0.0);
        self.oor.fill(0.0);
        self.front_id = 0;
        self.dist_crowd = 0.0;
        self.dist_neigh = INF_DISTANCE;
    }

    /// Copies essential optimization state (`flt`, `int`, `ova`, `oor`) from another individual.
    pub fn copy_essential_from(&mut self, other: &Self) {
        if self.flt.len() == other.flt.len() {
            self.flt.copy_from_slice(&other.flt);
        } else {
            self.flt = other.flt.clone();
        }
        if self.int.len() == other.int.len() {
            self.int.copy_from_slice(&other.int);
        } else {
            self.int = other.int.clone();
        }
        if self.ova.len() == other.ova.len() {
            self.ova.copy_from_slice(&other.ova);
        } else {
            self.ova = other.ova.clone();
        }
        if self.oor.len() == other.oor.len() {
            self.oor.copy_from_slice(&other.oor);
        } else {
            self.oor = other.oor.clone();
        }
    }

    /// Returns a slice of the continuous decision variables.
    pub fn flt(&self) -> &[f64] {
        &self.flt
    }

    /// Returns a slice of the discrete/integer decision variables.
    pub fn int(&self) -> &[i64] {
        &self.int
    }

    /// Returns a slice of the objective values.
    pub fn ova(&self) -> &[f64] {
        &self.ova
    }

    /// Returns a slice of the out-of-range constraint violation values.
    pub fn oor(&self) -> &[f64] {
        &self.oor
    }

    /// Returns the Pareto front rank (0 is non-dominated).
    pub fn front_id(&self) -> usize {
        self.front_id
    }

    /// Returns the crowding distance measure.
    pub fn dist_crowd(&self) -> f64 {
        self.dist_crowd
    }

    /// Returns the genotype distance to the nearest neighbor.
    pub fn dist_neigh(&self) -> f64 {
        self.dist_neigh
    }

    /// Returns a mutable slice of continuous decision variables.
    pub fn flt_mut(&mut self) -> &mut [f64] {
        &mut self.flt
    }

    /// Returns a mutable slice of discrete decision variables.
    pub fn int_mut(&mut self) -> &mut [i64] {
        &mut self.int
    }

    /// Returns a mutable slice of objective values.
    pub fn ova_mut(&mut self) -> &mut [f64] {
        &mut self.ova
    }

    /// Returns a mutable slice of out-of-range constraint violation values.
    pub fn oor_mut(&mut self) -> &mut [f64] {
        &mut self.oor
    }

    /// Returns `true` if the solution satisfies all constraints (all out-of-range values <= 0).
    pub fn is_feasible(&self) -> bool {
        self.oor.iter().all(|&u| u <= 0.0)
    }

    /// Returns the number of constraint violations (out-of-range values > 0).
    pub fn n_violations(&self) -> usize {
        self.oor.iter().filter(|&&u| u > 0.0).count()
    }

    /// Returns the sum of positive constraint violations.
    pub fn sum_oor(&self) -> f64 {
        self.oor.iter().copied().filter(|&u| u > 0.0).sum()
    }
}

/// Checks Pareto dominance between two vectors for minimization.
///
/// Returns `(a_dom_b, b_dom_a)`. A vector `u_a` dominates `u_b` iff:
/// 1. Both vectors have the same non-zero length;
/// 2. Every element of `u_a` is less than or equal to the corresponding element in `u_b`;
/// 3. At least one element of `u_a` is strictly less than the corresponding element in `u_b`.
pub fn pareto_min(u_a: &[f64], u_b: &[f64]) -> (bool, bool) {
    if u_a.len() != u_b.len() || u_a.is_empty() {
        return (false, false);
    }
    let mut a_le_b = true;
    let mut a_lt_b = false;
    let mut b_le_a = true;
    let mut b_lt_a = false;
    for i in 0..u_a.len() {
        if u_a[i] < u_b[i] {
            a_lt_b = true;
            b_le_a = false;
        } else if u_a[i] > u_b[i] {
            b_lt_a = true;
            a_le_b = false;
        }
    }
    (a_le_b && a_lt_b, b_le_a && b_lt_a)
}

/// Compares two solutions according to the Out-Of-Range (OOR) dominance framework (ASOC 2017 Alg. 1).
///
/// Returns `(a_dom_b, b_dom_a)`.
pub fn compare_solutions(aa: &Individual, bb: &Individual) -> (bool, bool) {
    let va = aa.n_violations();
    let vb = bb.n_violations();
    if va > 0 && vb > 0 {
        if va < vb {
            (true, false)
        } else if vb < va {
            (false, true)
        } else {
            let (a_dom, b_dom) = pareto_min(&aa.oor, &bb.oor);
            if !a_dom && !b_dom {
                pareto_min(&aa.ova, &bb.ova)
            } else {
                (a_dom, b_dom)
            }
        }
    } else if va > 0 && vb == 0 {
        (false, true)
    } else if va == 0 && vb > 0 {
        (true, false)
    } else {
        pareto_min(&aa.ova, &bb.ova)
    }
}

/// Computes the normalized Manhattan genotype distance between two individuals in decision space.
pub fn genotype_distance(aa: &Individual, bb: &Individual, f_min: &[f64], f_max: &[f64], i_min: &[i64], i_max: &[i64]) -> f64 {
    let n_flt = aa.flt.len().min(bb.flt.len()).min(f_min.len()).min(f_max.len());
    let n_int = aa.int.len().min(bb.int.len()).min(i_min.len()).min(i_max.len());

    let d_flt = if n_flt > 0 {
        let mut sum = 0.0;
        for i in 0..n_flt {
            let delta = f_max[i] - f_min[i] + 1.0e-15;
            sum += (aa.flt[i] - bb.flt[i]).abs() / delta;
        }
        sum / (n_flt as f64)
    } else {
        0.0
    };

    let d_int = if n_int > 0 {
        let mut sum = 0.0;
        for j in 0..n_int {
            let delta = (i_max[j] - i_min[j]) as f64 + 1.0e-15;
            sum += ((aa.int[j] - bb.int[j]).abs() as f64) / delta;
        }
        sum / (n_int as f64)
    } else {
        0.0
    };

    if n_flt > 0 && n_int > 0 {
        0.5 * (d_flt + d_int)
    } else if n_flt > 0 {
        d_flt
    } else if n_int > 0 {
        d_int
    } else {
        0.0
    }
}

/// Decides whether `aa` wins against `bb` in a fight according to ASOC 2017 Alg. 7.
///
/// Returns `true` if `aa` wins over `bb`.
#[allow(dead_code)]
pub(crate) fn fight(aa: &Individual, bb: &Individual, nf: usize, rng: &mut SmallRng) -> bool {
    let (a_dom, b_dom) = compare_solutions(aa, bb);
    if a_dom {
        return true;
    }
    if b_dom {
        return false;
    }
    if nf < 2 {
        if aa.dist_neigh > bb.dist_neigh {
            return true;
        }
        if bb.dist_neigh > aa.dist_neigh {
            return false;
        }
        return flip_coin(0.5, rng);
    }
    if aa.front_id < bb.front_id {
        return true;
    }
    if bb.front_id < aa.front_id {
        return false;
    }
    if aa.dist_crowd > bb.dist_crowd {
        return true;
    }
    if bb.dist_crowd > aa.dist_crowd {
        return false;
    }
    if aa.dist_neigh > bb.dist_neigh {
        return true;
    }
    if bb.dist_neigh > aa.dist_neigh {
        return false;
    }
    flip_coin(0.5, rng)
}

/// Sorts a slice of individuals according to feasibility, front rank, and objective values.
pub fn sort_solutions(sols: &mut [Individual], idx_ova: usize) {
    sols.sort_by(|aa, bb| {
        let va = aa.n_violations();
        let vb = bb.n_violations();
        if va == 0 && vb > 0 {
            return std::cmp::Ordering::Less;
        }
        if va > 0 && vb == 0 {
            return std::cmp::Ordering::Greater;
        }
        if va > 0 && vb > 0 {
            return va
                .cmp(&vb)
                .then_with(|| aa.sum_oor().total_cmp(&bb.sum_oor()))
                .then_with(|| aa.front_id.cmp(&bb.front_id))
                .then_with(|| {
                    let nf = aa.ova.len().min(bb.ova.len());
                    if nf == 0 {
                        std::cmp::Ordering::Equal
                    } else {
                        let idx = idx_ova.min(nf - 1);
                        aa.ova[idx].total_cmp(&bb.ova[idx])
                    }
                });
        }
        // Both feasible
        let nf = aa.ova.len().min(bb.ova.len());
        if nf > 1 {
            let idx = idx_ova.min(nf - 1);
            aa.front_id
                .cmp(&bb.front_id)
                .then_with(|| aa.ova[idx].total_cmp(&bb.ova[idx]))
                .then_with(|| bb.dist_crowd.total_cmp(&aa.dist_crowd))
        } else if nf == 1 {
            aa.ova[0].total_cmp(&bb.ova[0])
        } else {
            std::cmp::Ordering::Equal
        }
    });
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::rng::seed_group_rng;

    #[test]
    fn test_individual_basic() {
        let mut ind = Individual::new(3, 2, 2, 1);
        assert_eq!(ind.flt().len(), 3);
        assert_eq!(ind.int().len(), 2);
        assert_eq!(ind.ova().len(), 2);
        assert_eq!(ind.oor().len(), 1);
        assert_eq!(ind.front_id(), 0);
        assert_eq!(ind.dist_crowd(), 0.0);
        assert_eq!(ind.dist_neigh(), INF_DISTANCE);
        assert!(ind.is_feasible());
        assert_eq!(ind.n_violations(), 0);
        assert_eq!(ind.sum_oor(), 0.0);

        ind.flt_mut()[0] = 1.5;
        ind.int_mut()[0] = 42;
        ind.ova_mut()[0] = 3.0;
        ind.oor_mut()[0] = 0.5;
        ind.front_id = 2;
        ind.dist_crowd = 1.25;
        ind.dist_neigh = 0.8;

        assert!(!ind.is_feasible());
        assert_eq!(ind.n_violations(), 1);
        assert_eq!(ind.sum_oor(), 0.5);

        let mut other = Individual::new(3, 2, 2, 1);
        other.copy_essential_from(&ind);
        assert_eq!(other.flt()[0], 1.5);
        assert_eq!(other.int()[0], 42);
        assert_eq!(other.ova()[0], 3.0);
        assert_eq!(other.oor()[0], 0.5);
        // non-essential should remain default in other
        assert_eq!(other.front_id(), 0);
        assert_eq!(other.dist_crowd(), 0.0);
        assert_eq!(other.dist_neigh(), INF_DISTANCE);

        ind.reset();
        assert_eq!(ind.flt()[0], 0.0);
        assert_eq!(ind.int()[0], 0);
        assert_eq!(ind.ova()[0], 0.0);
        assert_eq!(ind.oor()[0], 0.0);
        assert_eq!(ind.front_id(), 0);
        assert_eq!(ind.dist_crowd(), 0.0);
        assert_eq!(ind.dist_neigh(), INF_DISTANCE);

        // Copy from different dimension individual
        let mut diff_ind = Individual::new(1, 1, 1, 1);
        diff_ind.copy_essential_from(&other);
        assert_eq!(diff_ind.flt().len(), 3);
        assert_eq!(diff_ind.int().len(), 2);
        assert_eq!(diff_ind.ova().len(), 2);
        assert_eq!(diff_ind.oor().len(), 1);
        assert_eq!(diff_ind.flt()[0], 1.5);
    }

    #[test]
    fn test_pareto_min() {
        assert_eq!(pareto_min(&[], &[]), (false, false));
        assert_eq!(pareto_min(&[1.0], &[1.0, 2.0]), (false, false));

        // Equal
        assert_eq!(pareto_min(&[1.0, 2.0], &[1.0, 2.0]), (false, false));

        // a dominates b
        assert_eq!(pareto_min(&[1.0, 1.5], &[1.0, 2.0]), (true, false));
        assert_eq!(pareto_min(&[0.5, 1.5], &[1.0, 2.0]), (true, false));

        // b dominates a
        assert_eq!(pareto_min(&[1.0, 2.5], &[1.0, 2.0]), (false, true));

        // Non-dominated / trade-off
        assert_eq!(pareto_min(&[0.5, 3.0], &[1.0, 2.0]), (false, false));
    }

    #[test]
    fn test_compare_solutions_asoc2017() {
        let mut aa = Individual::new(0, 0, 2, 2);
        let mut bb = Individual::new(0, 0, 2, 2);

        // Case 1: Both feasible, ova comparison
        aa.ova_mut().copy_from_slice(&[1.0, 2.0]);
        bb.ova_mut().copy_from_slice(&[2.0, 3.0]);
        assert_eq!(compare_solutions(&aa, &bb), (true, false));
        assert_eq!(compare_solutions(&bb, &aa), (false, true));

        // Case 2: One feasible, one infeasible
        bb.oor_mut()[0] = 0.1;
        assert_eq!(compare_solutions(&aa, &bb), (true, false));
        assert_eq!(compare_solutions(&bb, &aa), (false, true));

        // Case 3: Both infeasible, different number of violations
        aa.oor_mut()[0] = 0.2;
        bb.oor_mut()[0] = 0.1;
        bb.oor_mut()[1] = 0.1;
        assert_eq!(aa.n_violations(), 1);
        assert_eq!(bb.n_violations(), 2);
        assert_eq!(compare_solutions(&aa, &bb), (true, false));
        assert_eq!(compare_solutions(&bb, &aa), (false, true));

        // Case 4: Both infeasible, same violations, oor dominance
        aa.oor_mut().copy_from_slice(&[0.1, 0.2]);
        bb.oor_mut().copy_from_slice(&[0.2, 0.3]);
        assert_eq!(compare_solutions(&aa, &bb), (true, false));
        assert_eq!(compare_solutions(&bb, &aa), (false, true));

        // Case 5: Both infeasible, identical oor, fall back to ova
        aa.oor_mut().copy_from_slice(&[0.1, 0.2]);
        bb.oor_mut().copy_from_slice(&[0.1, 0.2]);
        aa.ova_mut().copy_from_slice(&[1.0, 1.0]);
        bb.ova_mut().copy_from_slice(&[2.0, 2.0]);
        assert_eq!(compare_solutions(&aa, &bb), (true, false));
        assert_eq!(compare_solutions(&bb, &aa), (false, true));

        // Trade-off on ova
        bb.ova_mut().copy_from_slice(&[0.5, 3.0]);
        assert_eq!(compare_solutions(&aa, &bb), (false, false));
    }

    #[test]
    fn test_genotype_distance() {
        let mut aa = Individual::new(2, 2, 1, 0);
        let mut bb = Individual::new(2, 2, 1, 0);

        aa.flt_mut().copy_from_slice(&[0.0, 5.0]);
        bb.flt_mut().copy_from_slice(&[1.0, 5.0]);

        aa.int_mut().copy_from_slice(&[0, 10]);
        bb.int_mut().copy_from_slice(&[2, 10]);

        let f_min = vec![0.0, 0.0];
        let f_max = vec![2.0, 10.0];
        let i_min = vec![0, 0];
        let i_max = vec![4, 20];

        // d_flt: (|0 - 1| / 2 + |5 - 5| / 10) / 2 = (0.5 + 0.0) / 2 = 0.25
        // d_int: (|0 - 2| / 4 + |10 - 10| / 20) / 2 = (0.5 + 0.0) / 2 = 0.25
        // avg = 0.25
        let d = genotype_distance(&aa, &bb, &f_min, &f_max, &i_min, &i_max);
        assert!((d - 0.25).abs() < 1e-12);

        // Continuous only
        let mut aa_c = Individual::new(2, 0, 1, 0);
        let mut bb_c = Individual::new(2, 0, 1, 0);
        aa_c.flt_mut().copy_from_slice(&[0.0, 5.0]);
        bb_c.flt_mut().copy_from_slice(&[1.0, 5.0]);
        let dc = genotype_distance(&aa_c, &bb_c, &f_min, &f_max, &[], &[]);
        assert!((dc - 0.25).abs() < 1e-12);

        // Discrete only
        let mut aa_d = Individual::new(0, 2, 1, 0);
        let mut bb_d = Individual::new(0, 2, 1, 0);
        aa_d.int_mut().copy_from_slice(&[0, 10]);
        bb_d.int_mut().copy_from_slice(&[2, 10]);
        let dd = genotype_distance(&aa_d, &bb_d, &[], &[], &i_min, &i_max);
        assert!((dd - 0.25).abs() < 1e-12);

        // Empty
        let aa_e = Individual::new(0, 0, 1, 0);
        let bb_e = Individual::new(0, 0, 1, 0);
        let de = genotype_distance(&aa_e, &bb_e, &[], &[], &[], &[]);
        assert_eq!(de, 0.0);
    }

    #[test]
    fn test_fight() {
        let mut rng = seed_group_rng(42, 0, 0, 0);
        let mut aa = Individual::new(1, 0, 2, 0);
        let mut bb = Individual::new(1, 0, 2, 0);

        // Dominance win
        aa.ova_mut().copy_from_slice(&[1.0, 1.0]);
        bb.ova_mut().copy_from_slice(&[2.0, 2.0]);
        assert_eq!(fight(&aa, &bb, 2, &mut rng), true);
        assert_eq!(fight(&bb, &aa, 2, &mut rng), false);

        // nf < 2: dist_neigh comparison
        aa.ova_mut().copy_from_slice(&[1.0, 1.0]);
        bb.ova_mut().copy_from_slice(&[1.0, 1.0]);
        aa.dist_neigh = 1.5;
        bb.dist_neigh = 1.0;
        assert_eq!(fight(&aa, &bb, 1, &mut rng), true);
        assert_eq!(fight(&bb, &aa, 1, &mut rng), false);

        // nf >= 2: different fronts
        aa.front_id = 0;
        bb.front_id = 1;
        assert_eq!(fight(&aa, &bb, 2, &mut rng), true);
        assert_eq!(fight(&bb, &aa, 2, &mut rng), false);

        // nf >= 2: same front, crowding distance
        bb.front_id = 0;
        aa.dist_crowd = 2.0;
        bb.dist_crowd = 1.0;
        assert_eq!(fight(&aa, &bb, 2, &mut rng), true);
        assert_eq!(fight(&bb, &aa, 2, &mut rng), false);

        // nf >= 2: same front, same crowding, dist_neigh fallback
        bb.dist_crowd = 2.0;
        aa.dist_neigh = 2.5;
        bb.dist_neigh = 1.5;
        assert_eq!(fight(&aa, &bb, 2, &mut rng), true);
        assert_eq!(fight(&bb, &aa, 2, &mut rng), false);

        // Coin toss when all equal
        bb.dist_neigh = 2.5;
        let _ = fight(&aa, &bb, 2, &mut rng);
        let _ = fight(&aa, &bb, 1, &mut rng);
    }

    #[test]
    fn test_sort_solutions() {
        let mut ind0 = Individual::new(0, 0, 2, 1); // Feasible, front 0, ova [1.0, 2.0], crowd 0.5
        ind0.ova_mut().copy_from_slice(&[1.0, 2.0]);
        ind0.front_id = 0;
        ind0.dist_crowd = 0.5;

        let mut ind1 = Individual::new(0, 0, 2, 1); // Feasible, front 0, ova [1.0, 2.0], crowd 1.5 (larger crowd -> should come first)
        ind1.ova_mut().copy_from_slice(&[1.0, 2.0]);
        ind1.front_id = 0;
        ind1.dist_crowd = 1.5;

        let mut ind2 = Individual::new(0, 0, 2, 1); // Feasible, front 1
        ind2.ova_mut().copy_from_slice(&[2.0, 2.0]);
        ind2.front_id = 1;

        let mut ind3 = Individual::new(0, 0, 2, 1); // Infeasible, 1 violation
        ind3.oor_mut()[0] = 0.1;
        ind3.front_id = 0;

        let mut ind4 = Individual::new(0, 0, 2, 2); // Infeasible, 2 violations
        ind4.oor_mut()[0] = 0.1;
        ind4.oor_mut()[1] = 0.2;

        let mut sols = vec![ind4.clone(), ind3.clone(), ind2.clone(), ind0.clone(), ind1.clone()];
        sort_solutions(&mut sols, 0);

        // Feasible comes first: ind1 (crowd 1.5) before ind0 (crowd 0.5)
        assert_eq!(sols[0].dist_crowd(), 1.5);
        assert_eq!(sols[1].dist_crowd(), 0.5);
        assert_eq!(sols[2].front_id(), 1);
        // Then infeasible: ind3 (1 viol) before ind4 (2 viols)
        assert_eq!(sols[3].n_violations(), 1);
        assert_eq!(sols[4].n_violations(), 2);

        // Single objective feasible sort
        let mut s0 = Individual::new(0, 0, 1, 0);
        s0.ova_mut()[0] = 5.0;
        let mut s1 = Individual::new(0, 0, 1, 0);
        s1.ova_mut()[0] = 2.0;
        let mut s_vec = vec![s0, s1];
        sort_solutions(&mut s_vec, 0);
        assert_eq!(s_vec[0].ova()[0], 2.0);
        assert_eq!(s_vec[1].ova()[0], 5.0);

        // Infeasible sub-comparisons
        let mut inf_a = Individual::new(0, 0, 2, 2);
        inf_a.oor_mut().copy_from_slice(&[0.1, 0.0]); // 1 viol, sum 0.1
        let mut inf_b = Individual::new(0, 0, 2, 2);
        inf_b.oor_mut().copy_from_slice(&[0.5, 0.0]); // 1 viol, sum 0.5
        let mut inf_vec = vec![inf_b.clone(), inf_a.clone()];
        sort_solutions(&mut inf_vec, 0);
        assert_eq!(inf_vec[0].sum_oor(), 0.1);

        // Same violations and sum_oor, different front_id
        let mut inf_c = inf_a.clone();
        inf_c.front_id = 2;
        let mut inf_vec2 = vec![inf_c, inf_a.clone()];
        sort_solutions(&mut inf_vec2, 0);
        assert_eq!(inf_vec2[0].front_id(), 0);

        // Same violations, sum_oor, front_id, different ova
        let mut inf_d = inf_a.clone();
        inf_d.ova_mut().copy_from_slice(&[10.0, 10.0]);
        let mut inf_vec3 = vec![inf_d, inf_a];
        sort_solutions(&mut inf_vec3, 0);
        assert_eq!(inf_vec3[0].ova()[0], 0.0);

        // Empty ova sort
        let e0 = Individual::new(0, 0, 0, 0);
        let e1 = Individual::new(0, 0, 0, 0);
        let mut e_vec = vec![e0, e1];
        sort_solutions(&mut e_vec, 0);
        assert_eq!(e_vec.len(), 2);
    }

    #[test]
    fn test_individual_clone_from_mismatched_oor_and_empty_comparison() {
        let mut s1 = Individual::new(1, 1, 1, 2);
        let s2 = Individual::new(1, 1, 1, 4);
        s1.clone_from(&s2);
        assert_eq!(s1.oor().len(), 4);

        let mut e0 = Individual::new(0, 0, 0, 1);
        let mut e1 = Individual::new(0, 0, 0, 1);
        e0.oor_mut()[0] = 1.0;
        e1.oor_mut()[0] = 1.0;
        let mut e_vec = vec![e0, e1];
        sort_solutions(&mut e_vec, 0);
        assert_eq!(e_vec.len(), 2);
    }
}
