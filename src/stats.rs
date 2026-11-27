use crate::StrError;
use crate::individual::Individual;
use russell_stat::{Histogram, Statistics};
use serde::{Deserialize, Serialize};
use std::fmt;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) use web_time::Instant;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) use std::time::Instant;

/// Summary statistics for a single evolutionary optimization run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stats {
    /// Total number of objective and constraint function evaluations.
    pub n_feval: usize,
    /// Total number of completed generations.
    pub n_generations: usize,
    /// Number of feasible candidate solutions in the final population.
    pub n_feasible: usize,
    /// Number of rank-0 non-dominated feasible solutions in the final population.
    pub n_rank0_feasible: usize,
    /// Elapsed wall-clock time in nanoseconds.
    pub elapsed_nanos: u128,
}

impl Stats {
    /// Returns the elapsed execution time in seconds.
    pub fn elapsed_seconds(&self) -> f64 {
        self.elapsed_nanos as f64 / 1.0e9
    }
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Evolutionary Optimization Statistics:")?;
        writeln!(f, "  Function evaluations : {}", self.n_feval)?;
        writeln!(f, "  Generations          : {}", self.n_generations)?;
        writeln!(f, "  Feasible solutions   : {}", self.n_feasible)?;
        writeln!(f, "  Rank-0 feasible sols : {}", self.n_rank0_feasible)?;
        write!(f, "  Elapsed time         : {:.6} s", self.elapsed_seconds())
    }
}

/// Computes the root-mean-square (RMS) error of Pareto front curve approximation `f1 - f1_of_f0(f0)`.
///
/// Evaluates only over feasible solutions in the first non-dominated front (`front_id == 0`).
/// Returns `None` if no feasible rank-0 solutions exist or if `ova` has fewer than 2 objectives.
pub fn calc_pareto_curve_error(sols: &[Individual], f1_of_f0: impl Fn(f64) -> f64) -> Option<f64> {
    let mut sum_sq = 0.0;
    let mut count = 0;
    for sol in sols {
        if sol.is_feasible() && sol.front_id() == 0 {
            if sol.ova().len() < 2 {
                return None;
            }
            let f0 = sol.ova()[0];
            let f1 = sol.ova()[1];
            let diff = f1 - f1_of_f0(f0);
            sum_sq += diff * diff;
            count += 1;
        }
    }
    if count == 0 { None } else { Some((sum_sq / count as f64).sqrt()) }
}

/// Helper function finding which segment range a coordinate falls into.
fn find_f0_spot(ranges: &[(f64, f64)], f0: f64) -> Option<usize> {
    if ranges.is_empty() {
        return None;
    }
    for (i, &(r_min, r_max)) in ranges.iter().enumerate() {
        if f0 >= r_min && f0 <= r_max {
            return Some(i);
        }
    }
    let last = ranges.len() - 1;
    if f0 > ranges[last].0 {
        return Some(last);
    }
    if f0 < ranges[0].1 {
        return Some(0);
    }
    None
}

/// Calculates the normalized polygonal arc length of the 2D Pareto front.
///
/// Collects feasible rank-0 solutions, sorts them in ascending order of `ova[0]`,
/// and sums Euclidean distances between consecutive points. If `f0_ranges` is provided,
/// chords bridging disconnected Pareto regions are omitted.
/// The accumulated length is divided by `arc_len_ref` (or 1.0 if `arc_len_ref <= 0.0`).
/// Returns `None` if fewer than two feasible rank-0 points exist.
pub fn calc_pareto_arc_length(sols: &[Individual], arc_len_ref: f64, f0_ranges: Option<&[(f64, f64)]>) -> Option<f64> {
    let mut pts: Vec<&Individual> = sols
        .iter()
        .filter(|s| s.is_feasible() && s.front_id() == 0 && s.ova().len() >= 2)
        .collect();
    if pts.len() < 2 {
        return None;
    }
    pts.sort_by(|aa, bb| aa.ova()[0].total_cmp(&bb.ova()[0]));

    let mut dist = 0.0;
    for w in pts.windows(2) {
        let prev = w[0];
        let cur = w[1];
        let prev_f0 = prev.ova()[0];
        let cur_f0 = cur.ova()[0];
        let prev_f1 = prev.ova()[1];
        let cur_f1 = cur.ova()[1];

        if let Some(ranges) = f0_ranges {
            let spot_a = find_f0_spot(ranges, prev_f0);
            let spot_b = find_f0_spot(ranges, cur_f0);
            match (spot_a, spot_b) {
                (Some(sa), Some(sb)) if sa == sb => {}
                _ => continue,
            }
        }

        let d0 = cur_f0 - prev_f0;
        let d1 = cur_f1 - prev_f1;
        dist += (d0 * d0 + d1 * d1).sqrt();
    }

    let denom = if arc_len_ref > 0.0 { arc_len_ref } else { 1.0 };
    Some(dist / denom)
}

/// Computes the root-mean-square (RMS) error of Pareto front surface approximation `err_fn(sol.ova())`.
///
/// Evaluates only over feasible solutions in the first non-dominated front (`front_id == 0`).
/// Returns `None` if no feasible rank-0 solutions exist.
pub fn calc_pareto_surface_error(sols: &[Individual], err_fn: impl Fn(&[f64]) -> f64) -> Option<f64> {
    let mut sum_sq = 0.0;
    let mut count = 0;
    for sol in sols {
        if sol.is_feasible() && sol.front_id() == 0 {
            let err = err_fn(sol.ova());
            sum_sq += err * err;
            count += 1;
        }
    }
    if count == 0 { None } else { Some((sum_sq / count as f64).sqrt()) }
}

/// Aggregated statistical results across multiple independent evolutionary optimization runs.
pub struct MultiStats {
    /// Number of independent optimization runs performed.
    pub n_samples: usize,
    /// Number of runs that converged to at least one feasible solution.
    pub n_feasible_runs: usize,
    /// Cumulative number of function evaluations across all runs.
    pub total_feval: usize,
    /// Mean wall-clock execution time per run in seconds.
    pub mean_elapsed_seconds: f64,
    /// Cumulative wall-clock execution time across all runs in seconds.
    pub total_elapsed_seconds: f64,
    /// Best objective values across feasible runs, organized as `[objective_idx][run_idx]`.
    pub best_ovas: Vec<Vec<f64>>,
    /// Overall best individual found across all runs.
    pub best_of_best: Option<Individual>,
    /// Statistical metrics (min, max, mean, standard deviation) per objective.
    pub f_stats: Vec<Statistics>,
}

impl MultiStats {
    /// Constructs a `russell_stat::Histogram` for the specified objective index.
    ///
    /// Stations are uniformly spaced from the minimum value to slightly above the maximum
    /// value to guarantee that all samples fall within the histogram bins.
    pub fn build_f_histogram(&self, idx_ova: usize, n_bins: usize) -> Result<Histogram<f64>, StrError> {
        if n_bins == 0 {
            return Err("n_bins must be greater than zero");
        }
        if idx_ova >= self.best_ovas.len() {
            return Err("idx_ova is out of bounds");
        }
        let data = &self.best_ovas[idx_ova];
        if data.is_empty() {
            return Err("no feasible runs to construct histogram");
        }

        let stat = &self.f_stats[idx_ova];
        let min_val = stat.min;
        let max_val = stat.max;
        let eps = if (max_val - min_val).abs() < 1.0e-12 {
            1.0e-6
        } else {
            (max_val - min_val) * 1.0e-6
        };
        let upper = max_val + eps;

        let mut stations = Vec::with_capacity(n_bins + 1);
        let step = (upper - min_val) / n_bins as f64;
        for i in 0..=n_bins {
            stations.push(min_val + (i as f64) * step);
        }

        let mut hist = Histogram::new(&stations)?;
        hist.count(data);
        Ok(hist)
    }
}

impl fmt::Display for MultiStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Multi-Trial Optimization Summary:")?;
        writeln!(f, "  Total samples        : {}", self.n_samples)?;
        writeln!(f, "  Feasible runs        : {}", self.n_feasible_runs)?;
        writeln!(f, "  Total evaluations    : {}", self.total_feval)?;
        writeln!(f, "  Mean elapsed time    : {:.6} s", self.mean_elapsed_seconds)?;
        writeln!(f, "  Total elapsed time   : {:.6} s", self.total_elapsed_seconds)?;
        for (j, stat) in self.f_stats.iter().enumerate() {
            writeln!(
                f,
                "  Objective f[{}]       : min = {:.6e}, max = {:.6e}, mean = {:.6e}, std_dev = {:.6e}",
                j, stat.min, stat.max, stat.mean, stat.std_dev
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_stats_display_and_elapsed() {
        let stats = Stats {
            n_feval: 1200,
            n_generations: 50,
            n_feasible: 40,
            n_rank0_feasible: 12,
            elapsed_nanos: 1_500_000_000,
        };
        assert!((stats.elapsed_seconds() - 1.5).abs() < 1e-9);
        let s = format!("{}", stats);
        assert!(s.contains("Function evaluations : 1200"));
        assert!(s.contains("Feasible solutions   : 40"));
    }

    #[test]
    fn test_calc_pareto_curve_error() {
        let mut sols = vec![Individual::new(1, 0, 2, 1), Individual::new(1, 0, 2, 1), Individual::new(1, 0, 2, 1)];
        sols[0].ova_mut()[0] = 1.0;
        sols[0].ova_mut()[1] = 2.0;
        sols[1].ova_mut()[0] = 2.0;
        sols[1].ova_mut()[1] = 4.0;
        // Infeasible solution
        sols[2].ova_mut()[0] = 3.0;
        sols[2].ova_mut()[1] = 6.0;
        sols[2].oor_mut()[0] = 0.5;

        let err = calc_pareto_curve_error(&sols, |f0| 2.0 * f0);
        assert_eq!(err, Some(0.0));

        let err2 = calc_pareto_curve_error(&sols, |f0| 2.0 * f0 + 1.0);
        assert!((err2.unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_calc_pareto_arc_length() {
        let mut sols = vec![Individual::new(1, 0, 2, 0), Individual::new(1, 0, 2, 0), Individual::new(1, 0, 2, 0)];
        sols[0].ova_mut()[0] = 0.0;
        sols[0].ova_mut()[1] = 0.0;
        sols[1].ova_mut()[0] = 3.0;
        sols[1].ova_mut()[1] = 4.0;
        sols[2].ova_mut()[0] = 6.0;
        sols[2].ova_mut()[1] = 8.0;

        let len = calc_pareto_arc_length(&sols, 10.0, None);
        assert!((len.unwrap() - 1.0).abs() < 1e-12);

        // Test with disjoint ranges
        let ranges = [(0.0, 3.0), (5.0, 7.0)];
        let len_disjoint = calc_pareto_arc_length(&sols, 1.0, Some(&ranges));
        assert_eq!(len_disjoint, Some(5.0)); // The chord between 3.0 and 6.0 is skipped
    }

    #[test]
    fn test_multi_stats_histogram() {
        let best_ovas = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0]];
        let f_stats = vec![Statistics::new(&best_ovas[0])];
        let mstats = MultiStats {
            n_samples: 5,
            n_feasible_runs: 5,
            total_feval: 5000,
            mean_elapsed_seconds: 0.1,
            total_elapsed_seconds: 0.5,
            best_ovas,
            best_of_best: None,
            f_stats,
        };

        let hist = mstats.build_f_histogram(0, 4).unwrap();
        assert_eq!(hist.get_counts().len(), 4);
        let s = format!("{}", mstats);
        assert!(s.contains("Total samples        : 5"));
    }

    #[test]
    fn test_stats_edge_cases() {
        let mut s_1obj = vec![Individual::new(1, 0, 1, 0)];
        s_1obj[0].ova_mut()[0] = 1.0;
        assert_eq!(calc_pareto_curve_error(&s_1obj, |f0| f0), None);

        assert_eq!(calc_pareto_arc_length(&s_1obj, 1.0, None), None);
        let mut s_2obj = vec![Individual::new(1, 0, 2, 0), Individual::new(1, 0, 2, 0)];
        s_2obj[0].ova_mut()[0] = 0.0;
        s_2obj[1].ova_mut()[0] = 1.0;
        assert_eq!(calc_pareto_arc_length(&s_2obj, 1.0, Some(&[])), Some(0.0));

        let best_ovas = vec![vec![2.0, 2.0, 2.0]];
        let f_stats = vec![Statistics::new(&best_ovas[0])];
        let mstats = MultiStats {
            n_samples: 3,
            n_feasible_runs: 3,
            total_feval: 300,
            mean_elapsed_seconds: 0.01,
            total_elapsed_seconds: 0.03,
            best_ovas,
            best_of_best: None,
            f_stats,
        };
        assert!(mstats.build_f_histogram(0, 0).is_err());
        assert!(mstats.build_f_histogram(5, 2).is_err());
        let hist_const = mstats.build_f_histogram(0, 2).unwrap();
        assert_eq!(hist_const.get_counts().len(), 2);

        let mstats_empty = MultiStats {
            n_samples: 1,
            n_feasible_runs: 0,
            total_feval: 100,
            mean_elapsed_seconds: 0.01,
            total_elapsed_seconds: 0.01,
            best_ovas: vec![vec![]],
            best_of_best: None,
            f_stats: vec![],
        };
        assert!(mstats_empty.build_f_histogram(0, 2).is_err());
    }
}
