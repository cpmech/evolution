#![allow(dead_code)]

pub use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};

/// Hashes input seed parameters using SplitMix64 rounds to produce a deterministic seed for `SmallRng`.
pub fn seed_group_rng(base_seed: u64, trial: usize, epoch: usize, group: usize) -> SmallRng {
    let mut z = base_seed.wrapping_add(0x9e3779b97f4a7c15);
    z = z.wrapping_add((trial as u64).wrapping_mul(0x517cc1b727220a95));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = z.wrapping_add((epoch as u64).wrapping_mul(0x94d049bb133111eb));
    z = (z ^ (z >> 27)).wrapping_mul(0x9e3779b97f4a7c15);
    z = z.wrapping_add((group as u64).wrapping_mul(0x31848bab));
    z = (z ^ (z >> 31)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = z ^ (z >> 31);
    SmallRng::seed_from_u64(z)
}

/// Returns `true` with probability `p` in [0.0, 1.0].
#[inline]
pub fn flip_coin(p: f64, rng: &mut SmallRng) -> bool {
    if p <= 0.0 {
        false
    } else if p >= 1.0 {
        true
    } else {
        rng.random_bool(p)
    }
}

/// Generates a uniform random float in [min, max].
#[inline]
pub fn rand_f64(min: f64, max: f64, rng: &mut SmallRng) -> f64 {
    if min >= max { min } else { rng.random_range(min..=max) }
}

/// Generates a uniform random `usize` in [0, max_exclusive).
#[inline]
pub fn rand_usize(max_exclusive: usize, rng: &mut SmallRng) -> usize {
    if max_exclusive <= 1 { 0 } else { rng.random_range(0..max_exclusive) }
}

/// Generates a uniform random `i64` in [min, max] inclusive.
#[inline]
pub fn rand_i64_inclusive(min: i64, max: i64, rng: &mut SmallRng) -> i64 {
    if min >= max { min } else { rng.random_range(min..=max) }
}

/// Shuffles elements of a slice in place.
#[inline]
pub fn shuffle_slice<T>(slice: &mut [T], rng: &mut SmallRng) {
    slice.shuffle(rng);
}

/// Fills disjoint pairs of indices from a shuffled slice of 0..n.
pub fn fill_random_pairs(indices: &mut [usize], pairs: &mut [(usize, usize)], rng: &mut SmallRng) {
    shuffle_slice(indices, rng);
    for (k, pair) in pairs.iter_mut().enumerate() {
        let i0 = indices[2 * k];
        let i1 = indices[2 * k + 1];
        *pair = (i0, i1);
    }
}

/// Samples `count` unique indices from `[start, end_exclusive)` into `out` without allocating.
pub fn sample_unique_range(start: usize, end_exclusive: usize, count: usize, out: &mut Vec<usize>, rng: &mut SmallRng) {
    out.clear();
    let total = end_exclusive.saturating_sub(start);
    if count == 0 || total == 0 {
        return;
    }
    let n_select = count.min(total);
    // Reservoir sampling / selection sampling
    let mut needed = n_select;
    let mut available = total;
    for val in start..end_exclusive {
        if rand_usize(available, rng) < needed {
            out.push(val);
            needed -= 1;
            if needed == 0 {
                break;
            }
        }
        available -= 1;
    }
    shuffle_slice(out, rng);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_rng_determinism() {
        let mut rng1 = seed_group_rng(12345, 0, 0, 0);
        let mut rng2 = seed_group_rng(12345, 0, 0, 0);
        let mut rng3 = seed_group_rng(12345, 0, 0, 1);

        let v1: Vec<f64> = (0..10).map(|_| rand_f64(0.0, 1.0, &mut rng1)).collect();
        let v2: Vec<f64> = (0..10).map(|_| rand_f64(0.0, 1.0, &mut rng2)).collect();
        let v3: Vec<f64> = (0..10).map(|_| rand_f64(0.0, 1.0, &mut rng3)).collect();

        assert_eq!(v1, v2);
        assert_ne!(v1, v3);
    }

    #[test]
    fn test_rng_helpers() {
        let mut rng = seed_group_rng(42, 1, 2, 3);

        // flip_coin
        assert_eq!(flip_coin(0.0, &mut rng), false);
        assert_eq!(flip_coin(1.0, &mut rng), true);
        let count_true = (0..1000).filter(|_| flip_coin(0.5, &mut rng)).count();
        assert!(count_true > 400 && count_true < 600);

        // rand_f64
        assert_eq!(rand_f64(5.0, 5.0, &mut rng), 5.0);
        for _ in 0..100 {
            let val = rand_f64(-2.5, 3.5, &mut rng);
            assert!(val >= -2.5 && val <= 3.5);
        }

        // rand_usize
        assert_eq!(rand_usize(0, &mut rng), 0);
        assert_eq!(rand_usize(1, &mut rng), 0);
        for _ in 0..100 {
            let u = rand_usize(5, &mut rng);
            assert!(u < 5);
        }

        // rand_i64_inclusive
        assert_eq!(rand_i64_inclusive(10, 10, &mut rng), 10);
        for _ in 0..100 {
            let v = rand_i64_inclusive(-5, 5, &mut rng);
            assert!(v >= -5 && v <= 5);
        }

        // shuffle_slice
        let mut items = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        shuffle_slice(&mut items, &mut rng);
        assert_eq!(items.len(), 10);
        let mut sorted = items.clone();
        sorted.sort();
        assert_eq!(sorted, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);

        // fill_random_pairs
        let mut idx = (0..8).collect::<Vec<_>>();
        let mut pairs = vec![(0, 0); 4];
        fill_random_pairs(&mut idx, &mut pairs, &mut rng);
        let mut seen = std::collections::HashSet::new();
        for (a, b) in pairs {
            assert_ne!(a, b);
            assert!(seen.insert(a));
            assert!(seen.insert(b));
        }
        assert_eq!(seen.len(), 8);

        // sample_unique_range
        let mut out = Vec::new();
        sample_unique_range(0, 0, 3, &mut out, &mut rng);
        assert!(out.is_empty());
        sample_unique_range(0, 10, 0, &mut out, &mut rng);
        assert!(out.is_empty());

        sample_unique_range(10, 20, 5, &mut out, &mut rng);
        assert_eq!(out.len(), 5);
        for &x in &out {
            assert!(x >= 10 && x < 20);
        }
        let unique_count: std::collections::HashSet<_> = out.iter().cloned().collect();
        assert_eq!(unique_count.len(), 5);

        // count > total
        sample_unique_range(0, 3, 10, &mut out, &mut rng);
        assert_eq!(out.len(), 3);
    }
}
