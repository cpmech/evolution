use crate::StrError;
use crate::individual::Individual;

/// Optional observer and history recorder passed to evolutionary optimization solvers.
///
/// Follows `russell_nonlin::Output` design by providing optional history vectors
/// and a user callback invoked at initial state and after each migration epoch.
pub struct Output<'a> {
    /// Optional user callback invoked at each recorded generation step.
    callback: Option<Box<dyn FnMut(usize, &[Individual]) -> Result<(), StrError> + 'a>>,
    /// Flag indicating whether best objective and feasibility history should be recorded.
    record_best_f0: bool,
    /// Recorded generation indices.
    generations: Vec<usize>,
    /// Recorded best feasible `f0` value at each generation.
    best_f0: Vec<f64>,
    /// Number of feasible individuals at each recorded generation.
    n_feasible: Vec<usize>,
}

impl<'a> Output<'a> {
    /// Creates a new empty `Output` instance with recording disabled.
    pub fn new() -> Self {
        Self {
            callback: None,
            record_best_f0: false,
            generations: Vec::new(),
            best_f0: Vec::new(),
            n_feasible: Vec::new(),
        }
    }

    /// Enables or disables history recording of `f0` and feasibility counts.
    pub fn set_recording(&mut self, enable: bool) -> &mut Self {
        self.record_best_f0 = enable;
        self
    }

    /// Sets a user-defined callback invoked at generation 0 and each migration step.
    pub fn set_callback<F>(&mut self, cb: F) -> &mut Self
    where
        F: FnMut(usize, &[Individual]) -> Result<(), StrError> + 'a,
    {
        self.callback = Some(Box::new(cb));
        self
    }

    /// Returns the slice of recorded generation numbers.
    pub fn generations(&self) -> &[usize] {
        &self.generations
    }

    /// Returns the slice of recorded best feasible `f0` objective values.
    pub fn best_f0(&self) -> &[f64] {
        &self.best_f0
    }

    /// Returns the slice of recorded counts of feasible solutions.
    pub fn n_feasible(&self) -> &[usize] {
        &self.n_feasible
    }

    /// Clears all recorded history buffers.
    pub fn clear(&mut self) {
        self.generations.clear();
        self.best_f0.clear();
        self.n_feasible.clear();
    }

    /// Internal hook invoked at generation 0 and after each migration epoch.
    pub(crate) fn step(&mut self, generation: usize, solutions: &[Individual]) -> Result<(), StrError> {
        if self.record_best_f0 {
            let mut n_feas = 0;
            let mut min_f0 = f64::INFINITY;
            for sol in solutions {
                if sol.is_feasible() {
                    n_feas += 1;
                    if let Some(&f0) = sol.ova().first() {
                        if f0 < min_f0 {
                            min_f0 = f0;
                        }
                    }
                }
            }

            self.generations.push(generation);
            self.best_f0.push(min_f0);
            self.n_feasible.push(n_feas);
        }

        if let Some(cb) = &mut self.callback {
            cb(generation, solutions)?;
        }

        Ok(())
    }
}

impl Default for Output<'_> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_output_recording_and_callback() {
        let call_count = std::cell::Cell::new(0);
        let mut out = Output::new();
        assert_eq!(out.generations().len(), 0);
        assert_eq!(out.best_f0().len(), 0);
        assert_eq!(out.n_feasible().len(), 0);

        out.set_recording(true);
        out.set_callback(|generation, sols| {
            call_count.set(call_count.get() + 1);
            assert_eq!(sols.len(), 2);
            assert_eq!(generation, 10);
            Ok(())
        });

        let mut sols = vec![Individual::new(1, 0, 1, 0), Individual::new(1, 0, 1, 0)];
        sols[0].ova_mut()[0] = 5.0;
        sols[1].ova_mut()[0] = 2.5;

        assert!(out.step(10, &sols).is_ok());
        assert_eq!(call_count.get(), 1);
        assert_eq!(out.generations(), &[10]);
        assert_eq!(out.best_f0(), &[2.5]);
        assert_eq!(out.n_feasible(), &[2]);

        out.clear();
        assert_eq!(out.generations().len(), 0);
        assert_eq!(out.best_f0().len(), 0);
        assert_eq!(out.n_feasible().len(), 0);
    }

    #[test]
    fn test_output_default() {
        let out = Output::default();
        assert_eq!(out.generations().len(), 0);
    }
}
