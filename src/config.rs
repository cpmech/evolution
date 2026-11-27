use crate::StrError;
use crate::enums::{CxInt, Initializer, MtInt};
use serde::{Deserialize, Serialize};

/// Configuration parameters for the evolutionary algorithm solver.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub(crate) n_sol: usize,
    pub(crate) n_groups: usize,
    pub(crate) t_max: usize,
    pub(crate) dt_exc: Option<usize>,
    pub(crate) dt_out: Option<usize>,
    pub(crate) c_de: f64,
    pub(crate) eps_h: f64,
    pub(crate) seed: u64,
    pub(crate) use_system_seed: bool,
    pub(crate) initializer: Initializer,
    pub(crate) gen_all: bool,
    pub(crate) norm_flt: bool,
    pub(crate) bin_int: bool,
    pub(crate) clear_flt_when_zero: bool,
    pub(crate) exc_tour: bool,
    pub(crate) exc_one: bool,
    pub(crate) cx_int: CxInt,
    pub(crate) int_pc: f64,
    pub(crate) mt_int: MtInt,
    pub(crate) int_pm: f64,
    pub(crate) int_n_changes: usize,
    pub(crate) parallel: bool,
    pub(crate) verbose: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self::new()
    }
}

impl Config {
    /// Creates a new `Config` with default optimization parameters.
    pub fn new() -> Self {
        Self {
            n_sol: 40,
            n_groups: 4,
            t_max: 100,
            dt_exc: None,
            dt_out: None,
            c_de: 0.8,
            eps_h: 1e-4,
            seed: 0,
            use_system_seed: false,
            initializer: Initializer::LatinHypercube { duplication: 2 },
            gen_all: false,
            norm_flt: false,
            bin_int: false,
            clear_flt_when_zero: false,
            exc_tour: true,
            exc_one: true,
            cx_int: CxInt::MultiPoint { n_cuts: 1 },
            int_pc: 0.8,
            mt_int: MtInt::Step,
            int_pm: 0.01,
            int_n_changes: 1,
            parallel: true,
            verbose: false,
        }
    }

    /// Computes the effective exchange generation interval.
    pub fn effective_dt_exc(&self) -> usize {
        if self.n_groups < 2 {
            1
        } else {
            self.dt_exc.unwrap_or((self.t_max / 10).max(1)).min(self.t_max)
        }
    }

    /// Computes the effective output generation interval.
    pub fn effective_dt_out(&self) -> usize {
        self.dt_out.unwrap_or((self.t_max / 5).max(1))
    }

    // Getters

    /// Returns the total population size.
    pub fn n_sol(&self) -> usize {
        self.n_sol
    }

    /// Returns the number of island groups.
    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// Returns the maximum number of generations.
    pub fn t_max(&self) -> usize {
        self.t_max
    }

    /// Returns the configured exchange interval if explicitly set.
    pub fn dt_exc(&self) -> Option<usize> {
        self.dt_exc
    }

    /// Returns the configured output interval if explicitly set.
    pub fn dt_out(&self) -> Option<usize> {
        self.dt_out
    }

    /// Returns the continuous differential evolution crossover probability.
    pub fn c_de(&self) -> f64 {
        self.c_de
    }

    /// Returns the equality constraint tolerance threshold.
    pub fn eps_h(&self) -> f64 {
        self.eps_h
    }

    /// Returns the base PRNG seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns whether entropy from the system should override the seed.
    pub fn use_system_seed(&self) -> bool {
        self.use_system_seed
    }

    /// Returns the population coordinate initialization strategy.
    pub fn initializer(&self) -> Initializer {
        self.initializer
    }

    /// Returns whether generation initializers sample across the whole population at once.
    pub fn gen_all(&self) -> bool {
        self.gen_all
    }

    /// Returns whether continuous variables are normalized to [0, 1] during differential evolution.
    pub fn norm_flt(&self) -> bool {
        self.norm_flt
    }

    /// Returns whether integer variables represent binary bits {0, 1}.
    pub fn bin_int(&self) -> bool {
        self.bin_int
    }

    /// Returns whether continuous variables are zeroed when their matching binary flag is 0.
    pub fn clear_flt_when_zero(&self) -> bool {
        self.clear_flt_when_zero
    }

    /// Returns whether tournament migration between adjacent islands is enabled.
    pub fn exc_tour(&self) -> bool {
        self.exc_tour
    }

    /// Returns whether single-individual random migration between paired islands is enabled.
    pub fn exc_one(&self) -> bool {
        self.exc_one
    }

    /// Returns the discrete crossover operator.
    pub fn cx_int(&self) -> CxInt {
        self.cx_int
    }

    /// Returns the discrete crossover probability.
    pub fn int_pc(&self) -> f64 {
        self.int_pc
    }

    /// Returns the discrete mutation operator.
    pub fn mt_int(&self) -> MtInt {
        self.mt_int
    }

    /// Returns the discrete mutation probability.
    pub fn int_pm(&self) -> f64 {
        self.int_pm
    }

    /// Returns the number of discrete bit/gene modifications per mutation.
    pub fn int_n_changes(&self) -> usize {
        self.int_n_changes
    }

    /// Returns whether parallel execution across groups is enabled.
    pub fn parallel(&self) -> bool {
        self.parallel
    }

    /// Returns whether verbose logging is enabled.
    pub fn verbose(&self) -> bool {
        self.verbose
    }

    // Setters

    /// Sets the total population size.
    pub fn set_n_sol(&mut self, n_sol: usize) -> &mut Self {
        self.n_sol = n_sol;
        self
    }

    /// Sets the number of island groups.
    pub fn set_n_groups(&mut self, n_groups: usize) -> &mut Self {
        self.n_groups = n_groups;
        self
    }

    /// Sets the maximum number of generations.
    pub fn set_t_max(&mut self, t_max: usize) -> &mut Self {
        self.t_max = t_max;
        self
    }

    /// Sets the exchange generation interval.
    pub fn set_dt_exc(&mut self, dt_exc: Option<usize>) -> &mut Self {
        self.dt_exc = dt_exc;
        self
    }

    /// Sets the output generation interval.
    pub fn set_dt_out(&mut self, dt_out: Option<usize>) -> &mut Self {
        self.dt_out = dt_out;
        self
    }

    /// Sets the continuous differential evolution crossover probability in [0.0, 1.0].
    pub fn set_c_de(&mut self, c_de: f64) -> Result<&mut Self, StrError> {
        if c_de.is_nan() || !(0.0..=1.0).contains(&c_de) {
            return Err("c_de must be in [0.0, 1.0]");
        }
        self.c_de = c_de;
        Ok(self)
    }

    /// Sets the equality constraint tolerance threshold (must be non-negative).
    pub fn set_eps_h(&mut self, eps_h: f64) -> Result<&mut Self, StrError> {
        if eps_h.is_nan() || eps_h < 0.0 {
            return Err("eps_h must be non-negative");
        }
        self.eps_h = eps_h;
        Ok(self)
    }

    /// Sets the base PRNG seed.
    pub fn set_seed(&mut self, seed: u64) -> &mut Self {
        self.seed = seed;
        self
    }

    /// Sets whether entropy from the system should override the seed.
    pub fn set_use_system_seed(&mut self, use_system_seed: bool) -> &mut Self {
        self.use_system_seed = use_system_seed;
        self
    }

    /// Sets the population coordinate initialization strategy.
    pub fn set_initializer(&mut self, initializer: Initializer) -> &mut Self {
        self.initializer = initializer;
        self
    }

    /// Sets whether generation initializers sample across the whole population at once.
    pub fn set_gen_all(&mut self, gen_all: bool) -> &mut Self {
        self.gen_all = gen_all;
        self
    }

    /// Sets whether continuous variables are normalized to [0, 1] during differential evolution.
    pub fn set_norm_flt(&mut self, norm_flt: bool) -> &mut Self {
        self.norm_flt = norm_flt;
        self
    }

    /// Sets whether integer variables represent binary bits {0, 1}.
    pub fn set_bin_int(&mut self, bin_int: bool) -> &mut Self {
        self.bin_int = bin_int;
        self
    }

    /// Sets whether continuous variables are zeroed when their matching binary flag is 0.
    pub fn set_clear_flt_when_zero(&mut self, clear_flt_when_zero: bool) -> &mut Self {
        self.clear_flt_when_zero = clear_flt_when_zero;
        self
    }

    /// Sets whether tournament migration between adjacent islands is enabled.
    pub fn set_exc_tour(&mut self, exc_tour: bool) -> &mut Self {
        self.exc_tour = exc_tour;
        self
    }

    /// Sets whether single-individual random migration between paired islands is enabled.
    pub fn set_exc_one(&mut self, exc_one: bool) -> &mut Self {
        self.exc_one = exc_one;
        self
    }

    /// Sets the discrete crossover operator.
    pub fn set_cx_int(&mut self, cx_int: CxInt) -> &mut Self {
        self.cx_int = cx_int;
        self
    }

    /// Sets the discrete crossover probability in [0.0, 1.0].
    pub fn set_int_pc(&mut self, int_pc: f64) -> Result<&mut Self, StrError> {
        if int_pc.is_nan() || !(0.0..=1.0).contains(&int_pc) {
            return Err("int_pc must be in [0.0, 1.0]");
        }
        self.int_pc = int_pc;
        Ok(self)
    }

    /// Sets the discrete mutation operator.
    pub fn set_mt_int(&mut self, mt_int: MtInt) -> &mut Self {
        self.mt_int = mt_int;
        self
    }

    /// Sets the discrete mutation probability in [0.0, 1.0].
    pub fn set_int_pm(&mut self, int_pm: f64) -> Result<&mut Self, StrError> {
        if int_pm.is_nan() || !(0.0..=1.0).contains(&int_pm) {
            return Err("int_pm must be in [0.0, 1.0]");
        }
        self.int_pm = int_pm;
        Ok(self)
    }

    /// Sets the number of discrete bit/gene modifications per mutation (must be at least 1).
    pub fn set_int_n_changes(&mut self, int_n_changes: usize) -> Result<&mut Self, StrError> {
        if int_n_changes < 1 {
            return Err("int_n_changes must be at least 1");
        }
        self.int_n_changes = int_n_changes;
        Ok(self)
    }

    /// Sets whether parallel execution across groups is enabled.
    pub fn set_parallel(&mut self, parallel: bool) -> &mut Self {
        self.parallel = parallel;
        self
    }

    /// Sets whether verbose logging is enabled.
    pub fn set_verbose(&mut self, verbose: bool) -> &mut Self {
        self.verbose = verbose;
        self
    }

    /// Validates all configuration parameters against variable counts.
    #[allow(dead_code)]
    pub(crate) fn validate(&self, n_flt: usize, n_int: usize) -> Result<(), StrError> {
        if n_flt + n_int == 0 {
            return Err("the number of design variables (n_flt + n_int) must be at least 1");
        }
        if self.n_sol < 6 {
            return Err("n_sol must be at least 6");
        }
        if self.n_groups < 1 {
            return Err("n_groups must be at least 1");
        }
        if self.n_groups > 1 && self.n_sol / self.n_groups < 4 {
            return Err("each group must have at least 4 individuals");
        }
        if self.t_max < 1 {
            return Err("t_max must be at least 1");
        }
        if self.c_de.is_nan() || !(0.0..=1.0).contains(&self.c_de) {
            return Err("c_de must be in [0.0, 1.0]");
        }
        if self.eps_h.is_nan() || self.eps_h < 0.0 {
            return Err("eps_h must be non-negative");
        }
        if self.int_pc.is_nan() || !(0.0..=1.0).contains(&self.int_pc) {
            return Err("int_pc must be in [0.0, 1.0]");
        }
        if self.int_pm.is_nan() || !(0.0..=1.0).contains(&self.int_pm) {
            return Err("int_pm must be in [0.0, 1.0]");
        }
        if self.int_n_changes < 1 {
            return Err("int_n_changes must be at least 1");
        }
        if let Initializer::LatinHypercube { duplication } = self.initializer {
            if duplication < 1 {
                return Err("LatinHypercube duplication must be at least 1");
            }
        }
        if let CxInt::MultiPoint { n_cuts } = self.cx_int {
            if n_cuts < 1 {
                return Err("MultiPoint n_cuts must be at least 1");
            }
        }
        if self.initializer == Initializer::Halton && n_flt > 1000 {
            return Err("Halton sequence supports at most 1000 continuous dimensions");
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_config_defaults_and_effective() {
        let mut cfg = Config::new();
        assert_eq!(cfg.n_sol(), 40);
        assert_eq!(cfg.n_groups(), 4);
        assert_eq!(cfg.t_max(), 100);
        assert_eq!(cfg.dt_exc(), None);
        assert_eq!(cfg.dt_out(), None);
        assert_eq!(cfg.effective_dt_exc(), 10);
        assert_eq!(cfg.effective_dt_out(), 20);
        assert!((cfg.c_de() - 0.8).abs() < 1e-12);
        assert!((cfg.eps_h() - 1e-4).abs() < 1e-12);
        assert_eq!(cfg.seed(), 0);
        assert_eq!(cfg.use_system_seed(), false);
        assert_eq!(cfg.initializer(), Initializer::LatinHypercube { duplication: 2 });
        assert_eq!(cfg.gen_all(), false);
        assert_eq!(cfg.norm_flt(), false);
        assert_eq!(cfg.bin_int(), false);
        assert_eq!(cfg.clear_flt_when_zero(), false);
        assert_eq!(cfg.exc_tour(), true);
        assert_eq!(cfg.exc_one(), true);
        assert_eq!(cfg.cx_int(), CxInt::MultiPoint { n_cuts: 1 });
        assert!((cfg.int_pc() - 0.8).abs() < 1e-12);
        assert_eq!(cfg.mt_int(), MtInt::Step);
        assert!((cfg.int_pm() - 0.01).abs() < 1e-12);
        assert_eq!(cfg.int_n_changes(), 1);
        assert_eq!(cfg.parallel(), true);
        assert_eq!(cfg.verbose(), false);

        // n_groups = 1 gives effective_dt_exc = 1
        cfg.set_n_groups(1);
        assert_eq!(cfg.effective_dt_exc(), 1);

        cfg.set_n_groups(4);
        cfg.set_dt_exc(Some(5));
        cfg.set_dt_out(Some(15));
        assert_eq!(cfg.effective_dt_exc(), 5);
        assert_eq!(cfg.effective_dt_out(), 15);
    }

    #[test]
    fn test_config_setters_and_serde() {
        let mut cfg = Config::default();
        cfg.set_n_sol(80)
            .set_n_groups(8)
            .set_t_max(500)
            .set_dt_exc(Some(25))
            .set_dt_out(Some(50))
            .set_c_de(0.9)
            .unwrap()
            .set_eps_h(1e-5)
            .unwrap()
            .set_seed(42)
            .set_use_system_seed(true)
            .set_initializer(Initializer::Halton)
            .set_gen_all(true)
            .set_norm_flt(true)
            .set_bin_int(true)
            .set_clear_flt_when_zero(true)
            .set_exc_tour(false)
            .set_exc_one(false)
            .set_cx_int(CxInt::OrderOx1)
            .set_int_pc(0.7)
            .unwrap()
            .set_mt_int(MtInt::Binary)
            .set_int_pm(0.05)
            .unwrap()
            .set_int_n_changes(2)
            .unwrap()
            .set_parallel(false)
            .set_verbose(true);

        assert_eq!(cfg.n_sol(), 80);
        assert_eq!(cfg.n_groups(), 8);
        assert_eq!(cfg.t_max(), 500);
        assert_eq!(cfg.dt_exc(), Some(25));
        assert_eq!(cfg.dt_out(), Some(50));
        assert!((cfg.c_de() - 0.9).abs() < 1e-12);
        assert!((cfg.eps_h() - 1e-5).abs() < 1e-12);
        assert_eq!(cfg.seed(), 42);
        assert_eq!(cfg.use_system_seed(), true);
        assert_eq!(cfg.initializer(), Initializer::Halton);
        assert_eq!(cfg.gen_all(), true);
        assert_eq!(cfg.norm_flt(), true);
        assert_eq!(cfg.bin_int(), true);
        assert_eq!(cfg.clear_flt_when_zero(), true);
        assert_eq!(cfg.exc_tour(), false);
        assert_eq!(cfg.exc_one(), false);
        assert_eq!(cfg.cx_int(), CxInt::OrderOx1);
        assert!((cfg.int_pc() - 0.7).abs() < 1e-12);
        assert_eq!(cfg.mt_int(), MtInt::Binary);
        assert!((cfg.int_pm() - 0.05).abs() < 1e-12);
        assert_eq!(cfg.int_n_changes(), 2);
        assert_eq!(cfg.parallel(), false);
        assert_eq!(cfg.verbose(), true);

        // Serde test
        let json = serde_json::to_string(&cfg).unwrap();
        let de: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(de.n_sol(), 80);
        assert_eq!(de.seed(), 42);
        assert_eq!(de.cx_int(), CxInt::OrderOx1);
    }

    #[test]
    fn test_config_setter_validation_errors() {
        let mut cfg = Config::new();
        assert_eq!(cfg.set_c_de(-0.1).unwrap_err(), "c_de must be in [0.0, 1.0]");
        assert_eq!(cfg.set_c_de(1.1).unwrap_err(), "c_de must be in [0.0, 1.0]");
        assert_eq!(cfg.set_c_de(f64::NAN).unwrap_err(), "c_de must be in [0.0, 1.0]");

        assert_eq!(cfg.set_eps_h(-0.01).unwrap_err(), "eps_h must be non-negative");
        assert_eq!(cfg.set_eps_h(f64::NAN).unwrap_err(), "eps_h must be non-negative");

        assert_eq!(cfg.set_int_pc(-0.1).unwrap_err(), "int_pc must be in [0.0, 1.0]");
        assert_eq!(cfg.set_int_pc(1.5).unwrap_err(), "int_pc must be in [0.0, 1.0]");
        assert_eq!(cfg.set_int_pc(f64::NAN).unwrap_err(), "int_pc must be in [0.0, 1.0]");

        assert_eq!(cfg.set_int_pm(-0.1).unwrap_err(), "int_pm must be in [0.0, 1.0]");
        assert_eq!(cfg.set_int_pm(1.1).unwrap_err(), "int_pm must be in [0.0, 1.0]");
        assert_eq!(cfg.set_int_pm(f64::NAN).unwrap_err(), "int_pm must be in [0.0, 1.0]");

        assert_eq!(cfg.set_int_n_changes(0).unwrap_err(), "int_n_changes must be at least 1");
    }

    #[test]
    fn test_config_validate_all_branches() {
        let mut cfg = Config::new();
        assert!(cfg.validate(1, 0).is_ok());
        assert!(cfg.validate(0, 1).is_ok());
        assert!(cfg.validate(2, 2).is_ok());

        // Zero design variables
        assert_eq!(
            cfg.validate(0, 0).unwrap_err(),
            "the number of design variables (n_flt + n_int) must be at least 1"
        );

        // n_sol < 6
        cfg.n_sol = 5;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "n_sol must be at least 6");
        cfg.n_sol = 40;

        // n_groups < 1
        cfg.n_groups = 0;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "n_groups must be at least 1");
        cfg.n_groups = 4;

        // n_sol / n_groups < 4
        cfg.n_sol = 10;
        cfg.n_groups = 3; // 10 / 3 = 3 < 4
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "each group must have at least 4 individuals");
        cfg.n_sol = 40;
        cfg.n_groups = 4;

        // t_max < 1
        cfg.t_max = 0;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "t_max must be at least 1");
        cfg.t_max = 100;

        // c_de invalid
        cfg.c_de = 1.5;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "c_de must be in [0.0, 1.0]");
        cfg.c_de = f64::NAN;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "c_de must be in [0.0, 1.0]");
        cfg.c_de = 0.8;

        // eps_h invalid
        cfg.eps_h = -1e-4;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "eps_h must be non-negative");
        cfg.eps_h = f64::NAN;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "eps_h must be non-negative");
        cfg.eps_h = 1e-4;

        // int_pc invalid
        cfg.int_pc = -0.5;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "int_pc must be in [0.0, 1.0]");
        cfg.int_pc = f64::NAN;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "int_pc must be in [0.0, 1.0]");
        cfg.int_pc = 0.8;

        // int_pm invalid
        cfg.int_pm = 1.1;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "int_pm must be in [0.0, 1.0]");
        cfg.int_pm = f64::NAN;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "int_pm must be in [0.0, 1.0]");
        cfg.int_pm = 0.01;

        // int_n_changes invalid
        cfg.int_n_changes = 0;
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "int_n_changes must be at least 1");
        cfg.int_n_changes = 1;

        // LatinHypercube duplication < 1
        cfg.initializer = Initializer::LatinHypercube { duplication: 0 };
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "LatinHypercube duplication must be at least 1");
        cfg.initializer = Initializer::LatinHypercube { duplication: 2 };

        // MultiPoint n_cuts < 1
        cfg.cx_int = CxInt::MultiPoint { n_cuts: 0 };
        assert_eq!(cfg.validate(1, 0).unwrap_err(), "MultiPoint n_cuts must be at least 1");
        cfg.cx_int = CxInt::MultiPoint { n_cuts: 1 };

        // Halton with n_flt > 1000
        cfg.initializer = Initializer::Halton;
        assert_eq!(
            cfg.validate(1001, 0).unwrap_err(),
            "Halton sequence supports at most 1000 continuous dimensions"
        );
        assert!(cfg.validate(1000, 0).is_ok());
    }
}
