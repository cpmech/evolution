use crate::StrError;
use crate::config::Config;
use crate::enums::Initializer;
use crate::individual::Individual;
use crate::problem::Problem;
use crate::rng::{flip_coin, rand_f64, rand_i64_inclusive, rand_usize, shuffle_slice};
use rand::rngs::SmallRng;

/// Precomputes the first 1000 prime numbers using a compile-time sieve.
const fn generate_first_1000_primes() -> [usize; 1000] {
    let mut primes = [0; 1000];
    let mut count = 0;
    let mut candidate = 2;
    while count < 1000 {
        let mut is_prime = true;
        let mut d = 2;
        while d * d <= candidate {
            if candidate % d == 0 {
                is_prime = false;
                break;
            }
            d += 1;
        }
        if is_prime {
            primes[count] = candidate;
            count += 1;
        }
        candidate += 1;
    }
    primes
}

/// The first 1000 prime numbers used as bases for the Halton sequence.
pub const PRIMES_1000: [usize; 1000] = generate_first_1000_primes();

/// Computes the Halton sequence value for a 0-based point index and dimension index.
pub fn halton_value(point_idx: usize, dim_idx: usize) -> Result<f64, StrError> {
    if dim_idx >= 1000 {
        return Err("dimension index exceeds the 1000 precomputed prime bases");
    }
    let p1 = PRIMES_1000[dim_idx];
    let mut p2 = p1 as f64;
    let mut sum = 0.0;
    let mut i = point_idx;
    let mut first = true;
    while first || i > 0 {
        let w = i % p1;
        sum += (w as f64) / p2;
        i /= p1;
        p2 *= p1 as f64;
        first = false;
    }
    Ok(sum)
}

/// Generates Latin Hypercube discrete strata using Beachkofski & Grandhi (2002) Improved Distributed Hypercube Sampling.
///
/// Returns a 2D array of strata indices `[dim][n_pts]`, where each row `dim` is a permutation of `0..n_pts`.
pub fn latin_hypercube_strata(dim: usize, n_pts: usize, duplication: usize, rng: &mut SmallRng) -> Result<Vec<Vec<usize>>, StrError> {
    if dim == 0 {
        return Err("dimension must be at least 1");
    }
    if n_pts == 0 {
        return Err("number of points must be at least 1");
    }
    if duplication == 0 {
        return Err("duplication must be at least 1");
    }

    if n_pts == 1 {
        return Ok(vec![vec![0]; dim]);
    }

    let d_opt = (n_pts as f64) / (n_pts as f64).powf(1.0 / (dim as f64));
    let mut avail: Vec<Vec<usize>> = (0..dim).map(|_| (0..n_pts).collect()).collect();
    let mut x: Vec<Vec<usize>> = vec![vec![0; n_pts]; dim];

    // Place point at n_pts - 1
    for d in 0..dim {
        let r = rand_usize(avail[d].len(), rng);
        x[d][n_pts - 1] = avail[d].swap_remove(r);
    }

    // Place points from n_pts - 2 down to 1
    for rem in (2..n_pts).rev() {
        let pt_idx = rem - 1;
        let m = duplication * rem;
        let mut candidates: Vec<Vec<usize>> = Vec::with_capacity(dim);

        for d in 0..dim {
            let mut cand_d: Vec<usize> = Vec::with_capacity(m);
            for _ in 0..duplication {
                cand_d.extend_from_slice(&avail[d]);
            }
            shuffle_slice(&mut cand_d, rng);
            candidates.push(cand_d);
        }

        let mut best_cand = 0;
        let mut min_diff = f64::INFINITY;

        for c in 0..m {
            let mut d_min_cand = f64::INFINITY;
            for k in rem..n_pts {
                let mut dist_sq = 0.0;
                for d in 0..dim {
                    let diff = candidates[d][c] as f64 - x[d][k] as f64;
                    dist_sq += diff * diff;
                }
                let dist = dist_sq.sqrt();
                if dist < d_min_cand {
                    d_min_cand = dist;
                }
            }

            let diff = (d_min_cand - d_opt).abs();
            if diff < min_diff {
                min_diff = diff;
                best_cand = c;
            }
        }

        for d in 0..dim {
            let chosen = candidates[d][best_cand];
            x[d][pt_idx] = chosen;
            if let Some(pos) = avail[d].iter().position(|&v| v == chosen) {
                avail[d].swap_remove(pos);
            }
        }
    }

    // Place last point at 0
    for d in 0..dim {
        x[d][0] = avail[d][0];
    }

    Ok(x)
}

/// Initializes continuous and discrete coordinates for a slice of individuals.
#[allow(dead_code)]
pub(crate) fn initialize_coords(
    flt_out: &mut [Vec<f64>],
    int_out: &mut [Vec<i64>],
    config: &Config,
    flt_min: &[f64],
    del_flt: &[f64],
    int_min: &[i64],
    int_max: &[i64],
    del_int: &[i64],
    rng: &mut SmallRng,
) -> Result<(), StrError> {
    let n_pts = flt_out.len();
    if n_pts == 0 {
        return Ok(());
    }
    let n_flt = flt_min.len();
    let n_int = int_min.len();

    // 1. Continuous variables
    if n_flt > 0 {
        match config.initializer {
            Initializer::LatinHypercube { duplication } => {
                let strata = latin_hypercube_strata(n_flt, n_pts, duplication, rng)?;
                if n_pts == 1 {
                    for j in 0..n_flt {
                        flt_out[0][j] = flt_min[j] + 0.5 * del_flt[j];
                    }
                } else {
                    let denom = (n_pts - 1) as f64;
                    for i in 0..n_pts {
                        for j in 0..n_flt {
                            flt_out[i][j] = flt_min[j] + (strata[j][i] as f64) * del_flt[j] / denom;
                        }
                    }
                }
            }
            Initializer::Halton => {
                for i in 0..n_pts {
                    for j in 0..n_flt {
                        let h = halton_value(i, j)?;
                        flt_out[i][j] = flt_min[j] + h * del_flt[j];
                    }
                }
            }
            Initializer::Uniform => {
                for i in 0..n_pts {
                    for j in 0..n_flt {
                        flt_out[i][j] = rand_f64(flt_min[j], flt_min[j] + del_flt[j], rng);
                    }
                }
            }
        }
    }

    // 2. Discrete variables
    if n_int > 0 {
        if config.bin_int {
            for i in 0..n_pts {
                for j in 0..n_int {
                    int_out[i][j] = if flip_coin(0.5, rng) { 1 } else { 0 };
                }
            }
        } else {
            match config.initializer {
                Initializer::LatinHypercube { duplication } if n_pts > 1 => {
                    let strata = latin_hypercube_strata(n_int, n_pts, duplication, rng)?;
                    let denom = (n_pts - 1) as i128;
                    for i in 0..n_pts {
                        for j in 0..n_int {
                            let s = strata[j][i] as i128;
                            let delta = del_int[j] as i128;
                            int_out[i][j] = int_min[j] + ((s * delta) / denom) as i64;
                        }
                    }
                }
                _ => {
                    for i in 0..n_pts {
                        for j in 0..n_int {
                            int_out[i][j] = rand_i64_inclusive(int_min[j], int_max[j], rng);
                        }
                    }
                }
            }
        }
    }

    // 3. Clear continuous when binary integer is zero
    if config.clear_flt_when_zero && config.bin_int && n_flt == n_int {
        for i in 0..n_pts {
            for j in 0..n_flt {
                if int_out[i][j] == 0 {
                    flt_out[i][j] = 0.0;
                }
            }
        }
    }

    Ok(())
}

/// Initializes continuous and discrete coordinates directly in a slice of individuals.
#[allow(dead_code)]
pub(crate) fn initialize_individuals<A>(sols: &mut [Individual], config: &Config, prob: &Problem<'_, A>, rng: &mut SmallRng) -> Result<(), StrError> {
    let n_pts = sols.len();
    if n_pts == 0 {
        return Ok(());
    }
    let n_flt = prob.n_flt();
    let n_int = prob.n_int();
    let flt_min = prob.flt_min();
    let del_flt = prob.del_flt();
    let int_min = prob.int_min();
    let int_max = prob.int_max();
    let del_int = prob.del_int();

    // 1. Continuous variables
    if n_flt > 0 {
        match config.initializer {
            Initializer::LatinHypercube { duplication } => {
                let strata = latin_hypercube_strata(n_flt, n_pts, duplication, rng)?;
                if n_pts == 1 {
                    for j in 0..n_flt {
                        sols[0].flt_mut()[j] = flt_min[j] + 0.5 * del_flt[j];
                    }
                } else {
                    let denom = (n_pts - 1) as f64;
                    for i in 0..n_pts {
                        for j in 0..n_flt {
                            sols[i].flt_mut()[j] = flt_min[j] + (strata[j][i] as f64) * del_flt[j] / denom;
                        }
                    }
                }
            }
            Initializer::Halton => {
                for i in 0..n_pts {
                    for j in 0..n_flt {
                        let h = halton_value(i, j)?;
                        sols[i].flt_mut()[j] = flt_min[j] + h * del_flt[j];
                    }
                }
            }
            Initializer::Uniform => {
                for i in 0..n_pts {
                    for j in 0..n_flt {
                        sols[i].flt_mut()[j] = rand_f64(flt_min[j], flt_min[j] + del_flt[j], rng);
                    }
                }
            }
        }
    }

    // 2. Discrete variables
    if n_int > 0 {
        if config.bin_int {
            for i in 0..n_pts {
                for j in 0..n_int {
                    sols[i].int_mut()[j] = if flip_coin(0.5, rng) { 1 } else { 0 };
                }
            }
        } else {
            match config.initializer {
                Initializer::LatinHypercube { duplication } if n_pts > 1 => {
                    let strata = latin_hypercube_strata(n_int, n_pts, duplication, rng)?;
                    let denom = (n_pts - 1) as i128;
                    for i in 0..n_pts {
                        for j in 0..n_int {
                            let s = strata[j][i] as i128;
                            let delta = del_int[j] as i128;
                            sols[i].int_mut()[j] = int_min[j] + ((s * delta) / denom) as i64;
                        }
                    }
                }
                _ => {
                    for i in 0..n_pts {
                        for j in 0..n_int {
                            sols[i].int_mut()[j] = rand_i64_inclusive(int_min[j], int_max[j], rng);
                        }
                    }
                }
            }
        }
    }

    // 3. Clear continuous when binary integer is zero
    if config.clear_flt_when_zero && config.bin_int && n_flt == n_int {
        for i in 0..n_pts {
            for j in 0..n_flt {
                if sols[i].int()[j] == 0 {
                    sols[i].flt_mut()[j] = 0.0;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::rng::seed_group_rng;

    #[test]
    fn test_primes_1000() {
        assert_eq!(PRIMES_1000[0], 2);
        assert_eq!(PRIMES_1000[1], 3);
        assert_eq!(PRIMES_1000[2], 5);
        assert_eq!(PRIMES_1000[3], 7);
        assert_eq!(PRIMES_1000[4], 11);
        assert_eq!(PRIMES_1000[999], 7919);
    }

    #[test]
    fn test_halton_values() {
        // Base 2 (dim 0):
        // i=0: 0.0
        // i=1: 0.5
        // i=2: 0.25
        // i=3: 0.75
        // i=4: 0.125
        assert_eq!(halton_value(0, 0).unwrap(), 0.0);
        assert!((halton_value(1, 0).unwrap() - 0.5).abs() < 1e-12);
        assert!((halton_value(2, 0).unwrap() - 0.25).abs() < 1e-12);
        assert!((halton_value(3, 0).unwrap() - 0.75).abs() < 1e-12);
        assert!((halton_value(4, 0).unwrap() - 0.125).abs() < 1e-12);

        // Base 3 (dim 1):
        // i=0: 0.0
        // i=1: 1/3
        // i=2: 2/3
        // i=3: 1/9
        assert_eq!(halton_value(0, 1).unwrap(), 0.0);
        assert!((halton_value(1, 1).unwrap() - 1.0 / 3.0).abs() < 1e-12);
        assert!((halton_value(2, 1).unwrap() - 2.0 / 3.0).abs() < 1e-12);
        assert!((halton_value(3, 1).unwrap() - 1.0 / 9.0).abs() < 1e-12);

        // Out of range dimension
        assert_eq!(
            halton_value(0, 1000).unwrap_err(),
            "dimension index exceeds the 1000 precomputed prime bases"
        );
    }

    #[test]
    fn test_latin_hypercube_strata_properties() {
        let mut rng = seed_group_rng(42, 0, 0, 0);

        // Edge case: n_pts == 1
        let s1 = latin_hypercube_strata(3, 1, 2, &mut rng).unwrap();
        assert_eq!(s1.len(), 3);
        for row in &s1 {
            assert_eq!(row, &[0]);
        }

        // Stratification property for dim=4, n_pts=20
        let dim = 4;
        let n_pts = 20;
        let strata = latin_hypercube_strata(dim, n_pts, 3, &mut rng).unwrap();
        assert_eq!(strata.len(), dim);
        for row in &strata {
            assert_eq!(row.len(), n_pts);
            let mut sorted = row.clone();
            sorted.sort();
            let expected: Vec<usize> = (0..n_pts).collect();
            assert_eq!(sorted, expected, "Each dimension must be a permutation of 0..n_pts");
        }

        // Invalid arguments
        assert_eq!(latin_hypercube_strata(0, 10, 1, &mut rng).unwrap_err(), "dimension must be at least 1");
        assert_eq!(
            latin_hypercube_strata(2, 0, 1, &mut rng).unwrap_err(),
            "number of points must be at least 1"
        );
        assert_eq!(latin_hypercube_strata(2, 10, 0, &mut rng).unwrap_err(), "duplication must be at least 1");
    }

    #[test]
    fn test_initialize_coords_all_initializers() {
        let mut rng = seed_group_rng(99, 0, 0, 0);
        let n_pts = 10;
        let flt_min = vec![-5.0, 10.0];
        let del_flt = vec![10.0, 10.0];
        let int_min = vec![0, -2];
        let int_max = vec![10, 2];
        let del_int = vec![10, 4];

        // 1. LatinHypercube
        let mut cfg = Config::new();
        cfg.set_initializer(Initializer::LatinHypercube { duplication: 2 });
        let mut flt_out = vec![vec![0.0; 2]; n_pts];
        let mut int_out = vec![vec![0i64; 2]; n_pts];
        initialize_coords(
            &mut flt_out,
            &mut int_out,
            &cfg,
            &flt_min,
            &del_flt,
            &int_min,
            &int_max,
            &del_int,
            &mut rng,
        )
        .unwrap();

        for i in 0..n_pts {
            assert!(flt_out[i][0] >= -5.0 && flt_out[i][0] <= 5.0);
            assert!(flt_out[i][1] >= 10.0 && flt_out[i][1] <= 20.0);
            assert!(int_out[i][0] >= 0 && int_out[i][0] <= 10);
            assert!(int_out[i][1] >= -2 && int_out[i][1] <= 2);
        }

        // 2. Halton
        cfg.set_initializer(Initializer::Halton);
        initialize_coords(
            &mut flt_out,
            &mut int_out,
            &cfg,
            &flt_min,
            &del_flt,
            &int_min,
            &int_max,
            &del_int,
            &mut rng,
        )
        .unwrap();
        for i in 0..n_pts {
            assert!(flt_out[i][0] >= -5.0 && flt_out[i][0] <= 5.0);
            assert!(flt_out[i][1] >= 10.0 && flt_out[i][1] <= 20.0);
        }

        // 3. Uniform
        cfg.set_initializer(Initializer::Uniform);
        initialize_coords(
            &mut flt_out,
            &mut int_out,
            &cfg,
            &flt_min,
            &del_flt,
            &int_min,
            &int_max,
            &del_int,
            &mut rng,
        )
        .unwrap();
        for i in 0..n_pts {
            assert!(flt_out[i][0] >= -5.0 && flt_out[i][0] <= 5.0);
            assert!(flt_out[i][1] >= 10.0 && flt_out[i][1] <= 20.0);
        }

        // 4. bin_int and clear_flt_when_zero
        cfg.set_bin_int(true);
        cfg.set_clear_flt_when_zero(true);
        initialize_coords(
            &mut flt_out,
            &mut int_out,
            &cfg,
            &flt_min,
            &del_flt,
            &int_min,
            &int_max,
            &del_int,
            &mut rng,
        )
        .unwrap();
        for i in 0..n_pts {
            for j in 0..2 {
                assert!(int_out[i][j] == 0 || int_out[i][j] == 1);
                if int_out[i][j] == 0 {
                    assert_eq!(flt_out[i][j], 0.0);
                }
            }
        }

        // 5. Edge case: n_pts == 0
        let mut empty_flt: Vec<Vec<f64>> = Vec::new();
        let mut empty_int: Vec<Vec<i64>> = Vec::new();
        initialize_coords(
            &mut empty_flt,
            &mut empty_int,
            &cfg,
            &flt_min,
            &del_flt,
            &int_min,
            &int_max,
            &del_int,
            &mut rng,
        )
        .unwrap();

        // 6. Edge case: n_pts == 1 with LatinHypercube
        let mut one_flt = vec![vec![0.0; 2]];
        let mut one_int = vec![vec![0i64; 2]];
        cfg.set_bin_int(false);
        cfg.set_initializer(Initializer::LatinHypercube { duplication: 2 });
        initialize_coords(
            &mut one_flt,
            &mut one_int,
            &cfg,
            &flt_min,
            &del_flt,
            &int_min,
            &int_max,
            &del_int,
            &mut rng,
        )
        .unwrap();
        assert_eq!(one_flt[0][0], 0.0); // -5.0 + 0.5 * 10 = 0.0
        assert_eq!(one_flt[0][1], 15.0); // 10.0 + 0.5 * 10 = 15.0
    }

    #[test]
    fn test_initialize_individuals() {
        let mut rng = seed_group_rng(42, 0, 0, 0);
        let prob = Problem::new(&[-5.0, 10.0], &[5.0, 20.0], &[0, -10], &[10, 10], 1, 0, 0, |_, _, _, _, _, _: &mut u8| {
            Ok(())
        })
        .unwrap();

        // 1. Uniform
        let mut cfg = Config::default();
        cfg.set_initializer(Initializer::Uniform);
        let mut sols = vec![Individual::new(2, 2, 1, 0); 10];
        initialize_individuals(&mut sols, &cfg, &prob, &mut rng).unwrap();
        for sol in &sols {
            assert!(sol.flt()[0] >= -5.0 && sol.flt()[0] <= 5.0);
            assert!(sol.flt()[1] >= 10.0 && sol.flt()[1] <= 20.0);
            assert!(sol.int()[0] >= 0 && sol.int()[0] <= 10);
            assert!(sol.int()[1] >= -10 && sol.int()[1] <= 10);
        }

        // 2. LatinHypercube
        cfg.set_initializer(Initializer::LatinHypercube { duplication: 2 });
        initialize_individuals(&mut sols, &cfg, &prob, &mut rng).unwrap();
        for sol in &sols {
            assert!(sol.flt()[0] >= -5.0 && sol.flt()[0] <= 5.0);
        }

        // 3. Halton
        cfg.set_initializer(Initializer::Halton);
        initialize_individuals(&mut sols, &cfg, &prob, &mut rng).unwrap();
        for sol in &sols {
            assert!(sol.flt()[0] >= -5.0 && sol.flt()[0] <= 5.0);
        }

        // 4. bin_int with clear_flt_when_zero
        cfg.set_bin_int(true);
        cfg.set_clear_flt_when_zero(true);
        initialize_individuals(&mut sols, &cfg, &prob, &mut rng).unwrap();
        for sol in &sols {
            assert!(sol.int()[0] == 0 || sol.int()[0] == 1);
            if sol.int()[0] == 0 {
                assert_eq!(sol.flt()[0], 0.0);
            }
        }

        // 5. Empty
        let mut empty_sols: Vec<Individual> = Vec::new();
        initialize_individuals(&mut empty_sols, &cfg, &prob, &mut rng).unwrap();
        assert!(empty_sols.is_empty());
    }

    #[test]
    fn test_generators_edge_cases() {
        let primes = generate_first_1000_primes();
        assert_eq!(primes[0], 2);
        assert_eq!(primes[999], 7919);

        let mut rng = seed_group_rng(42, 0, 0, 0);
        let prob = Problem::new_continuous(&[-5.0, 10.0], &[5.0, 20.0], 1, 0, 0, |_, _, _, _, _: &mut u8| Ok(())).unwrap();
        let mut cfg = Config::default();
        cfg.set_initializer(Initializer::LatinHypercube { duplication: 1 });
        let mut sols = vec![Individual::new(2, 0, 1, 0); 1];
        initialize_individuals(&mut sols, &cfg, &prob, &mut rng).unwrap();
        assert_eq!(sols[0].flt()[0], 0.0);
        assert_eq!(sols[0].flt()[1], 15.0);
    }
}
