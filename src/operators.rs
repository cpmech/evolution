#![allow(dead_code)]

use crate::enums::{CxInt, MtInt};
use crate::rng::{flip_coin, rand_f64, rand_i64_inclusive, rand_usize, sample_unique_range};
use rand::rngs::SmallRng;

/// Pre-allocated scratch workspace for evolutionary operators to eliminate heap allocations in hot loops.
#[derive(Clone, Debug)]
pub struct OperatorScratch {
    /// Buffer for crossover cut point indices.
    pub(crate) cuts: Vec<usize>,
    /// Buffer for mutation variable indices.
    pub(crate) mut_pos: Vec<usize>,
    /// Buffer for displacement mutation subtour core alleles.
    pub(crate) dm_core: Vec<i64>,
    /// Buffer for displacement mutation remaining alleles.
    pub(crate) dm_rem: Vec<i64>,
}

impl Default for OperatorScratch {
    fn default() -> Self {
        Self::new(0)
    }
}

impl OperatorScratch {
    /// Creates a new `OperatorScratch` pre-allocating capacities for `n_int` integer variables.
    pub fn new(n_int: usize) -> Self {
        Self {
            cuts: Vec::with_capacity(n_int.saturating_add(2)),
            mut_pos: Vec::with_capacity(n_int),
            dm_core: Vec::with_capacity(n_int),
            dm_rem: Vec::with_capacity(n_int),
        }
    }
}

/// Continuous Differential Evolution trial vector generation (ASOC 2017 Alg. 8).
///
/// Computes `x_new = x0 + F * (x1 - x2)` with probability `c_de` or for mandatory coordinate `ii`,
/// retaining target vector coordinates `x` otherwise. When `norm_flt` is enabled and domain width
/// `del_flt[i] > 0`, mutation is performed in normalized space `[0, 1]` before scaling back.
pub(crate) fn diff_evol(
    x_new: &mut [f64],
    x: &[f64],
    x0: &[f64],
    x1: &[f64],
    x2: &[f64],
    flt_min: &[f64],
    flt_max: &[f64],
    del_flt: &[f64],
    c_de: f64,
    norm_flt: bool,
    rng: &mut SmallRng,
) {
    if x_new.is_empty() {
        return;
    }
    let n = x_new.len();
    let ff = rand_f64(0.0, 1.0, rng);
    let ii = rand_usize(n, rng);
    for i in 0..n {
        if flip_coin(c_de, rng) || i == ii {
            if norm_flt && del_flt[i] > 0.0 {
                let inv = 1.0 / del_flt[i];
                let r0 = (x0[i] - flt_min[i]) * inv;
                let r1 = (x1[i] - flt_min[i]) * inv;
                let r2 = (x2[i] - flt_min[i]) * inv;
                let r_new = (r0 + ff * (r1 - r2)).clamp(0.0, 1.0);
                x_new[i] = (flt_min[i] + r_new * del_flt[i]).clamp(flt_min[i], flt_max[i]);
            } else {
                x_new[i] = (x0[i] + ff * (x1[i] - x2[i])).clamp(flt_min[i], flt_max[i]);
            }
        } else {
            x_new[i] = x[i];
        }
    }
}

/// Discrete crossover dispatcher and kernels for integer chromosomes.
///
/// Supports multi-point crossover and Davis's Order Crossover (OX1) for permutation encodings,
/// operating without dynamic heap allocations by reusing `scratch` buffers.
pub(crate) fn cx_int(
    a_out: &mut [i64],
    b_out: &mut [i64],
    aa: &[i64],
    bb: &[i64],
    method: CxInt,
    pc: f64,
    scratch: &mut OperatorScratch,
    rng: &mut SmallRng,
) {
    let size = a_out.len().min(b_out.len()).min(aa.len()).min(bb.len());
    if size == 0 {
        return;
    }
    match method {
        CxInt::MultiPoint { n_cuts } => {
            if !flip_coin(pc, rng) || size < 2 {
                a_out[..size].copy_from_slice(&aa[..size]);
                b_out[..size].copy_from_slice(&bb[..size]);
                return;
            }
            let k = n_cuts.max(1).min(size - 1);
            sample_unique_range(1, size, k, &mut scratch.cuts, rng);
            scratch.cuts.sort_unstable();
            scratch.cuts.push(size);

            let mut start = 0;
            let mut swap = false;
            for &cut in &scratch.cuts {
                if swap {
                    a_out[start..cut].copy_from_slice(&bb[start..cut]);
                    b_out[start..cut].copy_from_slice(&aa[start..cut]);
                } else {
                    a_out[start..cut].copy_from_slice(&aa[start..cut]);
                    b_out[start..cut].copy_from_slice(&bb[start..cut]);
                }
                swap = !swap;
                start = cut;
            }
        }
        CxInt::OrderOx1 => {
            if !flip_coin(pc, rng) || size < 3 {
                if size == 2 && flip_coin(pc, rng) {
                    a_out[..size].copy_from_slice(&bb[..size]);
                    b_out[..size].copy_from_slice(&aa[..size]);
                } else {
                    a_out[..size].copy_from_slice(&aa[..size]);
                    b_out[..size].copy_from_slice(&bb[..size]);
                }
                return;
            }
            let s = rand_usize(size - 1, rng);
            let max_len = if s == 0 { size - 1 } else { size - s };
            let t = s + 1 + rand_usize(max_len, rng);

            a_out[s..t].copy_from_slice(&bb[s..t]);
            b_out[s..t].copy_from_slice(&aa[s..t]);

            let a_core = &bb[s..t];
            let mut ja = t % size;
            for offset in 0..size {
                let k = (t + offset) % size;
                let val = aa[k];
                if !a_core.contains(&val) {
                    a_out[ja] = val;
                    ja = (ja + 1) % size;
                }
            }

            let b_core = &aa[s..t];
            let mut jb = t % size;
            for offset in 0..size {
                let k = (t + offset) % size;
                let val = bb[k];
                if !b_core.contains(&val) {
                    b_out[jb] = val;
                    jb = (jb + 1) % size;
                }
            }
        }
    }
}

/// Discrete mutation dispatcher and kernels for integer chromosomes.
///
/// Modifies `a_io` in place using step increments/decrements, binary bit-flips, or subtour
/// displacement mutation (DM) for permutation encodings.
pub(crate) fn mt_int(
    a_io: &mut [i64],
    method: MtInt,
    pm: f64,
    n_changes: usize,
    int_min: &[i64],
    int_max: &[i64],
    scratch: &mut OperatorScratch,
    rng: &mut SmallRng,
) {
    let size = a_io.len();
    if size == 0 {
        return;
    }
    match method {
        MtInt::Step => {
            if !flip_coin(pm, rng) {
                return;
            }
            let count = n_changes.max(1).min(size);
            sample_unique_range(0, size, count, &mut scratch.mut_pos, rng);
            for &idx in &scratch.mut_pos {
                let m = rand_i64_inclusive(1, 2, rng);
                let delta = if a_io[idx] == 0 { m } else { m.saturating_mul(a_io[idx].abs()) };
                let mutated = if flip_coin(0.5, rng) {
                    a_io[idx].saturating_add(delta)
                } else {
                    a_io[idx].saturating_sub(delta)
                };
                let min_val = match int_min.get(idx) {
                    Some(&val) => val,
                    None => i64::MIN,
                };
                let max_val = match int_max.get(idx) {
                    Some(&val) => val,
                    None => i64::MAX,
                };
                a_io[idx] = mutated.clamp(min_val, max_val);
            }
        }
        MtInt::Binary => {
            if !flip_coin(pm, rng) {
                return;
            }
            let count = n_changes.max(1).min(size);
            sample_unique_range(0, size, count, &mut scratch.mut_pos, rng);
            for &idx in &scratch.mut_pos {
                a_io[idx] = if a_io[idx] == 0 { 1 } else { 0 };
            }
        }
        MtInt::DisplacementDm => {
            if !flip_coin(pm, rng) || size < 2 {
                return;
            }
            if size == 2 {
                a_io.swap(0, 1);
                return;
            }
            let s = rand_usize(size - 1, rng);
            let max_len = (size - 1).min(size - s);
            let len = 1 + rand_usize(max_len, rng);
            let t = s + len;

            scratch.dm_core.clear();
            scratch.dm_core.extend_from_slice(&a_io[s..t]);
            scratch.dm_rem.clear();
            scratch.dm_rem.extend_from_slice(&a_io[..s]);
            scratch.dm_rem.extend_from_slice(&a_io[t..]);

            let n_rem = scratch.dm_rem.len();
            let ins = rand_usize(n_rem + 1, rng);

            a_io[..ins].copy_from_slice(&scratch.dm_rem[..ins]);
            a_io[ins..(ins + len)].copy_from_slice(&scratch.dm_core);
            a_io[(ins + len)..].copy_from_slice(&scratch.dm_rem[ins..]);
        }
    }
}

/// Clears continuous variables to zero whenever their corresponding integer topology indicator is zero.
pub(crate) fn apply_clear_flt_when_zero(flt: &mut [f64], int: &[i64]) {
    if flt.len() == int.len() {
        for (f, &d) in flt.iter_mut().zip(int.iter()) {
            if d == 0 {
                *f = 0.0;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::rng::seed_group_rng;

    #[test]
    fn test_operator_scratch_new_and_default() {
        let scratch = OperatorScratch::new(16);
        assert!(scratch.cuts.capacity() >= 18);
        assert!(scratch.mut_pos.capacity() >= 16);
        assert!(scratch.dm_core.capacity() >= 16);
        assert!(scratch.dm_rem.capacity() >= 16);

        let default_scratch = OperatorScratch::default();
        assert_eq!(default_scratch.cuts.len(), 0);
        assert_eq!(default_scratch.mut_pos.len(), 0);
        assert_eq!(default_scratch.dm_core.len(), 0);
        assert_eq!(default_scratch.dm_rem.len(), 0);

        let cloned = scratch.clone();
        assert_eq!(cloned.cuts.len(), 0);
        assert!(!format!("{:?}", scratch).is_empty());
    }

    #[test]
    fn test_diff_evol_empty() {
        let mut rng = seed_group_rng(42, 0, 0, 0);
        let mut x_new: [f64; 0] = [];
        let x: [f64; 0] = [];
        let x0: [f64; 0] = [];
        let x1: [f64; 0] = [];
        let x2: [f64; 0] = [];
        let flt_min: [f64; 0] = [];
        let flt_max: [f64; 0] = [];
        let del_flt: [f64; 0] = [];

        diff_evol(&mut x_new, &x, &x0, &x1, &x2, &flt_min, &flt_max, &del_flt, 0.8, false, &mut rng);
        assert!(x_new.is_empty());
    }

    #[test]
    fn test_diff_evol_unnormalized() {
        let mut rng = seed_group_rng(101, 0, 0, 0);
        let mut x_new = vec![0.0; 4];
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let x0 = vec![0.0, 0.0, 0.0, 0.0];
        let x1 = vec![5.0, 5.0, 5.0, 5.0];
        let x2 = vec![1.0, 1.0, 1.0, 1.0];
        let flt_min = vec![-10.0, -10.0, -10.0, -10.0];
        let flt_max = vec![10.0, 10.0, 10.0, 10.0];
        let del_flt = vec![20.0, 20.0, 20.0, 20.0];

        diff_evol(&mut x_new, &x, &x0, &x1, &x2, &flt_min, &flt_max, &del_flt, 1.0, false, &mut rng);
        for i in 0..4 {
            assert!(x_new[i] >= flt_min[i] && x_new[i] <= flt_max[i]);
            // With c_de = 1.0, each element mutates to x0[i] + ff * (x1[i] - x2[i]) = 0.0 + ff * 4.0
            assert!(x_new[i] >= 0.0 && x_new[i] <= 4.0);
        }
    }

    #[test]
    fn test_diff_evol_normalized() {
        let mut rng = seed_group_rng(202, 0, 0, 0);
        let mut x_new = vec![0.0; 4];
        let x = vec![0.0; 4];
        let x0 = vec![2.0, 3.0, 4.0, 5.0];
        let x1 = vec![8.0, 9.0, 10.0, 10.0];
        let x2 = vec![1.0, 1.0, 2.0, 2.0];
        let flt_min = vec![0.0; 4];
        let flt_max = vec![10.0; 4];
        let del_flt = vec![10.0; 4];

        diff_evol(&mut x_new, &x, &x0, &x1, &x2, &flt_min, &flt_max, &del_flt, 1.0, true, &mut rng);
        for i in 0..4 {
            assert!(x_new[i] >= flt_min[i] && x_new[i] <= flt_max[i]);
        }
    }

    #[test]
    fn test_diff_evol_zero_width_bound() {
        let mut rng = seed_group_rng(303, 0, 0, 0);
        let mut x_new = vec![0.0; 2];
        let x = vec![3.0, 7.0];
        let x0 = vec![3.0, 7.0];
        let x1 = vec![3.0, 7.0];
        let x2 = vec![3.0, 7.0];
        let flt_min = vec![3.0, 7.0];
        let flt_max = vec![3.0, 7.0];
        let del_flt = vec![0.0, 0.0];

        // norm_flt = true with del_flt == 0.0 falls back to unnormalized branch
        diff_evol(&mut x_new, &x, &x0, &x1, &x2, &flt_min, &flt_max, &del_flt, 1.0, true, &mut rng);
        assert_eq!(x_new[0], 3.0);
        assert_eq!(x_new[1], 7.0);

        diff_evol(&mut x_new, &x, &x0, &x1, &x2, &flt_min, &flt_max, &del_flt, 1.0, false, &mut rng);
        assert_eq!(x_new[0], 3.0);
        assert_eq!(x_new[1], 7.0);
    }

    #[test]
    fn test_diff_evol_c_de_extremes() {
        let mut rng = seed_group_rng(404, 0, 0, 0);
        let n = 10;
        let mut x_new = vec![0.0; n];
        let x = vec![-500.0; n];
        let x0 = vec![100.0; n];
        let x1 = vec![200.0; n];
        let x2 = vec![100.0; n];
        let flt_min = vec![-1000.0; n];
        let flt_max = vec![1000.0; n];
        let del_flt = vec![2000.0; n];

        // c_de = 0.0: exactly one coordinate (the mandatory index ii) mutates
        for _ in 0..20 {
            diff_evol(&mut x_new, &x, &x0, &x1, &x2, &flt_min, &flt_max, &del_flt, 0.0, false, &mut rng);
            let mutated_count = x_new.iter().filter(|&&val| val != -500.0).count();
            assert_eq!(mutated_count, 1);
        }

        // c_de = 1.0: all coordinates mutate
        diff_evol(&mut x_new, &x, &x0, &x1, &x2, &flt_min, &flt_max, &del_flt, 1.0, false, &mut rng);
        let mutated_count = x_new.iter().filter(|&&val| val != -500.0).count();
        assert_eq!(mutated_count, n);
    }

    #[test]
    fn test_diff_evol_bounds_clamping() {
        let mut rng = seed_group_rng(505, 0, 0, 0);
        let mut x_new = vec![0.0; 2];
        let x = vec![0.0; 2];
        let x0 = vec![5.0, -5.0];
        let x1 = vec![100.0, -100.0];
        let x2 = vec![0.0, 0.0];
        let flt_min = vec![-2.0, -2.0];
        let flt_max = vec![2.0, 2.0];
        let del_flt = vec![4.0, 4.0];

        diff_evol(&mut x_new, &x, &x0, &x1, &x2, &flt_min, &flt_max, &del_flt, 1.0, false, &mut rng);
        assert_eq!(x_new[0], 2.0);
        assert_eq!(x_new[1], -2.0);
    }

    #[test]
    fn test_cx_int_multi_point_edge_cases() {
        let mut rng = seed_group_rng(606, 0, 0, 0);
        let mut scratch = OperatorScratch::new(4);

        // size = 0
        let mut a_out: [i64; 0] = [];
        let mut b_out: [i64; 0] = [];
        let aa: [i64; 0] = [];
        let bb: [i64; 0] = [];
        cx_int(
            &mut a_out,
            &mut b_out,
            &aa,
            &bb,
            CxInt::MultiPoint { n_cuts: 1 },
            1.0,
            &mut scratch,
            &mut rng,
        );

        // size = 1
        let mut a1 = [0];
        let mut b1 = [0];
        let aa1 = [42];
        let bb1 = [99];
        cx_int(&mut a1, &mut b1, &aa1, &bb1, CxInt::MultiPoint { n_cuts: 1 }, 1.0, &mut scratch, &mut rng);
        assert_eq!(a1[0], 42);
        assert_eq!(b1[0], 99);

        // size = 2, pc = 0.0 (no crossover)
        let mut a2 = [0, 0];
        let mut b2 = [0, 0];
        let aa2 = [10, 20];
        let bb2 = [30, 40];
        cx_int(&mut a2, &mut b2, &aa2, &bb2, CxInt::MultiPoint { n_cuts: 1 }, 0.0, &mut scratch, &mut rng);
        assert_eq!(a2, [10, 20]);
        assert_eq!(b2, [30, 40]);

        // size = 2, pc = 1.0, n_cuts = 1
        cx_int(&mut a2, &mut b2, &aa2, &bb2, CxInt::MultiPoint { n_cuts: 1 }, 1.0, &mut scratch, &mut rng);
        // Cut must be at index 1: a_out gets [aa2[0], bb2[1]], b_out gets [bb2[0], aa2[1]]
        assert_eq!(a2, [10, 40]);
        assert_eq!(b2, [30, 20]);
    }

    #[test]
    fn test_cx_int_multi_point_cuts() {
        let mut rng = seed_group_rng(707, 0, 0, 0);
        let mut scratch = OperatorScratch::new(10);
        let n = 10;
        let aa = vec![1; n];
        let bb = vec![2; n];
        let mut a_out = vec![0; n];
        let mut b_out = vec![0; n];

        // 3 cuts
        cx_int(
            &mut a_out,
            &mut b_out,
            &aa,
            &bb,
            CxInt::MultiPoint { n_cuts: 3 },
            1.0,
            &mut scratch,
            &mut rng,
        );
        for i in 0..n {
            assert!(
                (a_out[i] == 1 && b_out[i] == 2) || (a_out[i] == 2 && b_out[i] == 1),
                "allele mismatch at {i}"
            );
        }
    }

    #[test]
    fn test_cx_int_order_ox1_edge_cases() {
        let mut rng = seed_group_rng(808, 0, 0, 0);
        let mut scratch = OperatorScratch::new(4);

        // size = 0
        let mut a_out: [i64; 0] = [];
        let mut b_out: [i64; 0] = [];
        let aa: [i64; 0] = [];
        let bb: [i64; 0] = [];
        cx_int(&mut a_out, &mut b_out, &aa, &bb, CxInt::OrderOx1, 1.0, &mut scratch, &mut rng);

        // size = 1
        let mut a1 = [0];
        let mut b1 = [0];
        let aa1 = [7];
        let bb1 = [9];
        cx_int(&mut a1, &mut b1, &aa1, &bb1, CxInt::OrderOx1, 1.0, &mut scratch, &mut rng);
        assert_eq!(a1[0], 7);
        assert_eq!(b1[0], 9);

        // size = 2, pc = 0.0
        let mut a2 = [0, 0];
        let mut b2 = [0, 0];
        let aa2 = [1, 2];
        let bb2 = [2, 1];
        cx_int(&mut a2, &mut b2, &aa2, &bb2, CxInt::OrderOx1, 0.0, &mut scratch, &mut rng);
        assert_eq!(a2, [1, 2]);
        assert_eq!(b2, [2, 1]);

        // size = 2, pc = 1.0 (swaps)
        cx_int(&mut a2, &mut b2, &aa2, &bb2, CxInt::OrderOx1, 1.0, &mut scratch, &mut rng);
        assert_eq!(a2, [2, 1]);
        assert_eq!(b2, [1, 2]);

        // size = 4, pc = 0.0 (copies)
        let mut a4 = [0; 4];
        let mut b4 = [0; 4];
        let aa4 = [0, 1, 2, 3];
        let bb4 = [3, 2, 1, 0];
        cx_int(&mut a4, &mut b4, &aa4, &bb4, CxInt::OrderOx1, 0.0, &mut scratch, &mut rng);
        assert_eq!(a4, aa4);
        assert_eq!(b4, bb4);
    }

    #[test]
    fn test_cx_int_order_ox1_random_trials() {
        let mut rng = seed_group_rng(909, 0, 0, 0);
        let mut scratch = OperatorScratch::new(32);

        let sizes = [3, 4, 5, 8, 12, 17, 25];
        for trial in 0..200 {
            let n = sizes[trial % sizes.len()];
            let mut aa: Vec<i64> = (0..n as i64).collect();
            let mut bb: Vec<i64> = (0..n as i64).collect();
            crate::rng::shuffle_slice(&mut aa, &mut rng);
            crate::rng::shuffle_slice(&mut bb, &mut rng);

            let mut a_out = vec![0; n];
            let mut b_out = vec![0; n];

            cx_int(&mut a_out, &mut b_out, &aa, &bb, CxInt::OrderOx1, 1.0, &mut scratch, &mut rng);

            // Assert valid bijective permutation
            let mut sorted_a = a_out.clone();
            sorted_a.sort_unstable();
            let expected: Vec<i64> = (0..n as i64).collect();
            assert_eq!(sorted_a, expected, "trial {trial}: a_out not a permutation of 0..{n}");

            let mut sorted_b = b_out.clone();
            sorted_b.sort_unstable();
            assert_eq!(sorted_b, expected, "trial {trial}: b_out not a permutation of 0..{n}");
        }
    }

    #[test]
    fn test_mt_int_step() {
        let mut rng = seed_group_rng(1001, 0, 0, 0);
        let mut scratch = OperatorScratch::new(10);

        // size = 0
        let mut empty: [i64; 0] = [];
        let min_empty: [i64; 0] = [];
        let max_empty: [i64; 0] = [];
        mt_int(&mut empty, MtInt::Step, 1.0, 1, &min_empty, &max_empty, &mut scratch, &mut rng);

        // pm = 0.0: no changes
        let mut a = [10, 20, 30];
        let int_min = [-50, -50, -50];
        let int_max = [50, 50, 50];
        mt_int(&mut a, MtInt::Step, 0.0, 2, &int_min, &int_max, &mut scratch, &mut rng);
        assert_eq!(a, [10, 20, 30]);

        // a[i] == 0 mutates by m in {1, 2}
        let mut hit_add = false;
        let mut hit_sub = false;
        let z_min = [-10];
        let z_max = [10];
        for _ in 0..100 {
            let mut a_zero = [0];
            mt_int(&mut a_zero, MtInt::Step, 1.0, 1, &z_min, &z_max, &mut scratch, &mut rng);
            assert!(a_zero[0] == 1 || a_zero[0] == 2 || a_zero[0] == -1 || a_zero[0] == -2);
            if a_zero[0] > 0 {
                hit_add = true;
            }
            if a_zero[0] < 0 {
                hit_sub = true;
            }
        }
        assert!(hit_add && hit_sub);

        // negative value
        let mut a_neg = [-5];
        let neg_min = [-50];
        let neg_max = [50];
        mt_int(&mut a_neg, MtInt::Step, 1.0, 1, &neg_min, &neg_max, &mut scratch, &mut rng);
        // delta is 5 or 10 -> mutated is -5 +/- (5 or 10) -> in {-15, -10, 0, 5}
        assert!(a_neg[0] >= -15 && a_neg[0] <= 5);

        // bound clamping
        let mut a_clamp = [10];
        let c_min = [10];
        let c_max = [10];
        mt_int(&mut a_clamp, MtInt::Step, 1.0, 1, &c_min, &c_max, &mut scratch, &mut rng);
        assert_eq!(a_clamp[0], 10);
    }

    #[test]
    fn test_mt_int_binary() {
        let mut rng = seed_group_rng(1102, 0, 0, 0);
        let mut scratch = OperatorScratch::new(8);

        // size = 0
        let mut empty: [i64; 0] = [];
        let min_empty: [i64; 0] = [];
        let max_empty: [i64; 0] = [];
        mt_int(&mut empty, MtInt::Binary, 1.0, 1, &min_empty, &max_empty, &mut scratch, &mut rng);

        // pm = 0.0: no changes
        let mut a = [0, 1, 0, 1];
        let int_min = [0; 4];
        let int_max = [1; 4];
        mt_int(&mut a, MtInt::Binary, 0.0, 2, &int_min, &int_max, &mut scratch, &mut rng);
        assert_eq!(a, [0, 1, 0, 1]);

        // pm = 1.0, n_changes = 3 on length 8
        let mut bits = [0; 8];
        mt_int(&mut bits, MtInt::Binary, 1.0, 3, &int_min, &int_max, &mut scratch, &mut rng);
        let ones_count = bits.iter().filter(|&&b| b == 1).count();
        assert_eq!(ones_count, 3);
        for &b in &bits {
            assert!(b == 0 || b == 1);
        }

        // flip 1 to 0
        let mut ones = [1; 4];
        mt_int(&mut ones, MtInt::Binary, 1.0, 2, &int_min, &int_max, &mut scratch, &mut rng);
        let zeros_count = ones.iter().filter(|&&b| b == 0).count();
        assert_eq!(zeros_count, 2);
    }

    #[test]
    fn test_mt_int_displacement_dm_edge_cases() {
        let mut rng = seed_group_rng(1203, 0, 0, 0);
        let mut scratch = OperatorScratch::new(4);
        let min_dummy = [0; 4];
        let max_dummy = [10; 4];

        // size = 0
        let mut empty: [i64; 0] = [];
        mt_int(&mut empty, MtInt::DisplacementDm, 1.0, 1, &min_dummy, &max_dummy, &mut scratch, &mut rng);

        // size = 1
        let mut a1 = [42];
        mt_int(&mut a1, MtInt::DisplacementDm, 1.0, 1, &min_dummy, &max_dummy, &mut scratch, &mut rng);
        assert_eq!(a1[0], 42);

        // size = 2, pm = 0.0
        let mut a2 = [10, 20];
        mt_int(&mut a2, MtInt::DisplacementDm, 0.0, 1, &min_dummy, &max_dummy, &mut scratch, &mut rng);
        assert_eq!(a2, [10, 20]);

        // size = 2, pm = 1.0 (swaps)
        mt_int(&mut a2, MtInt::DisplacementDm, 1.0, 1, &min_dummy, &max_dummy, &mut scratch, &mut rng);
        assert_eq!(a2, [20, 10]);
    }

    #[test]
    fn test_mt_int_displacement_dm_random_trials() {
        let mut rng = seed_group_rng(1304, 0, 0, 0);
        let mut scratch = OperatorScratch::new(32);
        let min_dummy = vec![0; 32];
        let max_dummy = vec![100; 32];

        let sizes = [3, 4, 6, 9, 13, 20];
        for trial in 0..200 {
            let n = sizes[trial % sizes.len()];
            let mut a_io: Vec<i64> = (0..n as i64).collect();
            crate::rng::shuffle_slice(&mut a_io, &mut rng);

            mt_int(&mut a_io, MtInt::DisplacementDm, 1.0, 1, &min_dummy, &max_dummy, &mut scratch, &mut rng);

            let mut sorted = a_io.clone();
            sorted.sort_unstable();
            let expected: Vec<i64> = (0..n as i64).collect();
            assert_eq!(sorted, expected, "trial {trial}: permutation broken for size {n}");
        }
    }

    #[test]
    fn test_apply_clear_flt_when_zero() {
        let mut flt = vec![1.5, 2.5, 3.5, 4.5];
        let int_mismatch = vec![1, 0];
        // Mismatched length does nothing
        apply_clear_flt_when_zero(&mut flt, &int_mismatch);
        assert_eq!(flt, vec![1.5, 2.5, 3.5, 4.5]);

        let int = vec![1, 0, 1, 0];
        apply_clear_flt_when_zero(&mut flt, &int);
        assert_eq!(flt, vec![1.5, 0.0, 3.5, 0.0]);
    }

    #[test]
    fn test_mt_int_step_short_bounds() {
        let mut rng = seed_group_rng(42, 0, 0, 0);
        let mut scratch = OperatorScratch::new(1);
        let mut ind = vec![5];
        mt_int(&mut ind, MtInt::Step, 1.0, 1, &[], &[], &mut scratch, &mut rng);
        assert_ne!(ind[0], 5);
    }
}
