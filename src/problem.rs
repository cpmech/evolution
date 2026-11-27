use crate::StrError;
use std::sync::Arc;

/// Default argument type when no user workspace state is required.
pub type NoArgs = u8;

type StandardFn<'a, A> = Arc<dyn Fn(&mut [f64], &mut [f64], &mut [f64], &[f64], &[i64], &mut A) -> Result<(), StrError> + Send + Sync + 'a>;

type DirectOorFn<'a, A> = Arc<dyn Fn(&mut [f64], &mut [f64], &[f64], &[i64], &mut A) -> Result<(), StrError> + Send + Sync + 'a>;

#[derive(Clone)]
#[allow(dead_code)]
pub(crate) enum EvalKind<'a, A> {
    Standard(StandardFn<'a, A>),
    DirectOor(DirectOorFn<'a, A>),
}

/// Defines the objective functions, constraints, and variable bounds of an optimization problem.
#[derive(Clone)]
pub struct Problem<'a, A> {
    pub(crate) nf: usize,
    pub(crate) ng: usize,
    pub(crate) nh: usize,
    pub(crate) nu: usize,
    pub(crate) flt_min: Vec<f64>,
    pub(crate) flt_max: Vec<f64>,
    pub(crate) del_flt: Vec<f64>,
    pub(crate) int_min: Vec<i64>,
    pub(crate) int_max: Vec<i64>,
    pub(crate) del_int: Vec<i64>,
    pub(crate) eval_kind: EvalKind<'a, A>,
}

impl<'a, A> Problem<'a, A> {
    /// Creates a new mixed continuous-integer problem with standard inequality and equality constraints.
    pub fn new<F>(
        flt_min: &[f64],
        flt_max: &[f64],
        int_min: &[i64],
        int_max: &[i64],
        nf: usize,
        ng: usize,
        nh: usize,
        calc_fgh: F,
    ) -> Result<Self, StrError>
    where
        F: Fn(&mut [f64], &mut [f64], &mut [f64], &[f64], &[i64], &mut A) -> Result<(), StrError> + Send + Sync + 'a,
    {
        Self::validate_bounds(flt_min, flt_max, int_min, int_max, nf)?;
        let del_flt = flt_min.iter().zip(flt_max.iter()).map(|(min, max)| max - min).collect();
        let del_int = int_min.iter().zip(int_max.iter()).map(|(min, max)| max - min).collect();
        Ok(Self {
            nf,
            ng,
            nh,
            nu: ng + nh,
            flt_min: flt_min.to_vec(),
            flt_max: flt_max.to_vec(),
            del_flt,
            int_min: int_min.to_vec(),
            int_max: int_max.to_vec(),
            del_int,
            eval_kind: EvalKind::Standard(Arc::new(calc_fgh)),
        })
    }

    /// Creates a continuous-only problem with standard inequality and equality constraints.
    pub fn new_continuous<F>(flt_min: &[f64], flt_max: &[f64], nf: usize, ng: usize, nh: usize, calc_fgh: F) -> Result<Self, StrError>
    where
        F: Fn(&mut [f64], &mut [f64], &mut [f64], &[f64], &mut A) -> Result<(), StrError> + Send + Sync + 'a,
    {
        Self::validate_bounds(flt_min, flt_max, &[], &[], nf)?;
        let del_flt = flt_min.iter().zip(flt_max.iter()).map(|(min, max)| max - min).collect();
        let wrapper = move |f: &mut [f64], g: &mut [f64], h: &mut [f64], x: &[f64], _y: &[i64], args: &mut A| calc_fgh(f, g, h, x, args);
        Ok(Self {
            nf,
            ng,
            nh,
            nu: ng + nh,
            flt_min: flt_min.to_vec(),
            flt_max: flt_max.to_vec(),
            del_flt,
            int_min: Vec::new(),
            int_max: Vec::new(),
            del_int: Vec::new(),
            eval_kind: EvalKind::Standard(Arc::new(wrapper)),
        })
    }

    /// Creates a mixed problem with direct Out-Of-Range (OOR) constraints.
    pub fn new_oor<F>(flt_min: &[f64], flt_max: &[f64], int_min: &[i64], int_max: &[i64], nf: usize, nu: usize, calc_fu: F) -> Result<Self, StrError>
    where
        F: Fn(&mut [f64], &mut [f64], &[f64], &[i64], &mut A) -> Result<(), StrError> + Send + Sync + 'a,
    {
        Self::validate_bounds(flt_min, flt_max, int_min, int_max, nf)?;
        let del_flt = flt_min.iter().zip(flt_max.iter()).map(|(min, max)| max - min).collect();
        let del_int = int_min.iter().zip(int_max.iter()).map(|(min, max)| max - min).collect();
        Ok(Self {
            nf,
            ng: 0,
            nh: 0,
            nu,
            flt_min: flt_min.to_vec(),
            flt_max: flt_max.to_vec(),
            del_flt,
            int_min: int_min.to_vec(),
            int_max: int_max.to_vec(),
            del_int,
            eval_kind: EvalKind::DirectOor(Arc::new(calc_fu)),
        })
    }

    fn validate_bounds(flt_min: &[f64], flt_max: &[f64], int_min: &[i64], int_max: &[i64], nf: usize) -> Result<(), StrError> {
        if nf == 0 {
            return Err("nf must be at least 1");
        }
        if flt_min.len() != flt_max.len() {
            return Err("flt_min and flt_max must have the same length");
        }
        if int_min.len() != int_max.len() {
            return Err("int_min and int_max must have the same length");
        }
        if flt_min.is_empty() && int_min.is_empty() {
            return Err("total number of variables (n_flt + n_int) must be at least 1");
        }
        for (i, (&min, &max)) in flt_min.iter().zip(flt_max.iter()).enumerate() {
            if !min.is_finite() || !max.is_finite() {
                return Err("continuous variable bounds must be finite numbers");
            }
            if min > max {
                return Err("continuous variable lower bound exceeds upper bound");
            }
            let _ = i;
        }
        for (j, (&min, &max)) in int_min.iter().zip(int_max.iter()).enumerate() {
            if min > max {
                return Err("discrete variable lower bound exceeds upper bound");
            }
            let _ = j;
        }
        Ok(())
    }

    /// Evaluates objectives and out-of-range constraint violations for given decision variables.
    #[allow(dead_code)]
    pub(crate) fn evaluate(
        &self,
        ova: &mut [f64],
        oor: &mut [f64],
        scratch_g: &mut [f64],
        scratch_h: &mut [f64],
        flt: &[f64],
        int: &[i64],
        eps_h: f64,
        args: &mut A,
    ) -> Result<(), StrError> {
        ova.fill(0.0);
        oor.fill(0.0);
        scratch_g.fill(0.0);
        scratch_h.fill(0.0);

        match &self.eval_kind {
            EvalKind::Standard(calc_fgh) => {
                calc_fgh(ova, scratch_g, scratch_h, flt, int, args)?;
                for k in 0..self.ng {
                    oor[k] = (-scratch_g[k]).max(0.0);
                }
                for l in 0..self.nh {
                    oor[self.ng + l] = (scratch_h[l].abs() - eps_h).max(0.0);
                }
            }
            EvalKind::DirectOor(calc_fu) => {
                calc_fu(ova, oor, flt, int, args)?;
                for m in 0..self.nu {
                    oor[m] = oor[m].max(0.0);
                }
            }
        }

        for val in ova.iter().chain(oor.iter()) {
            if val.is_nan() {
                return Err("NaN detected in objective or constraint evaluation");
            }
        }

        Ok(())
    }

    /// Returns the number of objective functions.
    pub fn nf(&self) -> usize {
        self.nf
    }

    /// Returns the number of inequality constraints.
    pub fn ng(&self) -> usize {
        self.ng
    }

    /// Returns the number of equality constraints.
    pub fn nh(&self) -> usize {
        self.nh
    }

    /// Returns the total number of out-of-range constraints.
    pub fn nu(&self) -> usize {
        self.nu
    }

    /// Returns the number of continuous design variables.
    pub fn n_flt(&self) -> usize {
        self.flt_min.len()
    }

    /// Returns the number of discrete design variables.
    pub fn n_int(&self) -> usize {
        self.int_min.len()
    }

    /// Returns the slice of continuous lower bounds.
    pub fn flt_min(&self) -> &[f64] {
        &self.flt_min
    }

    /// Returns the slice of continuous upper bounds.
    pub fn flt_max(&self) -> &[f64] {
        &self.flt_max
    }

    /// Returns the slice of continuous variable ranges (max - min).
    pub fn del_flt(&self) -> &[f64] {
        &self.del_flt
    }

    /// Returns the slice of discrete lower bounds.
    pub fn int_min(&self) -> &[i64] {
        &self.int_min
    }

    /// Returns the slice of discrete upper bounds.
    pub fn int_max(&self) -> &[i64] {
        &self.int_max
    }

    /// Returns the slice of discrete variable ranges (max - min).
    pub fn del_int(&self) -> &[i64] {
        &self.del_int
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_problem_new_continuous() {
        let prob = Problem::new_continuous(&[0.0, -1.0], &[2.0, 3.0], 1, 1, 1, |f, g, h, x, _args: &mut NoArgs| {
            f[0] = x[0] * x[0] + x[1] * x[1];
            g[0] = x[0] + x[1] - 1.0; // g >= 0
            h[0] = x[0] - x[1]; // h == 0
            Ok(())
        })
        .unwrap();

        assert_eq!(prob.nf(), 1);
        assert_eq!(prob.ng(), 1);
        assert_eq!(prob.nh(), 1);
        assert_eq!(prob.nu(), 2);
        assert_eq!(prob.n_flt(), 2);
        assert_eq!(prob.n_int(), 0);
        assert_eq!(prob.flt_min(), &[0.0, -1.0]);
        assert_eq!(prob.flt_max(), &[2.0, 3.0]);
        assert_eq!(prob.del_flt(), &[2.0, 4.0]);
        assert!(prob.int_min().is_empty());
        assert!(prob.int_max().is_empty());
        assert!(prob.del_int().is_empty());

        let mut ova = [0.0];
        let mut oor = [0.0, 0.0];
        let mut scratch_g = [0.0];
        let mut scratch_h = [0.0];
        let mut args = 0u8;

        // Feasible point (x0 = 1, x1 = 1) -> f = 2, g = 1 >= 0 -> oor[0] = 0, h = 0 -> oor[1] = 0
        prob.evaluate(&mut ova, &mut oor, &mut scratch_g, &mut scratch_h, &[1.0, 1.0], &[], 1e-4, &mut args)
            .unwrap();
        assert!((ova[0] - 2.0).abs() < 1e-12);
        assert_eq!(oor[0], 0.0);
        assert_eq!(oor[1], 0.0);

        // Infeasible point (x0 = 0, x1 = 0) -> g = -1 -> oor[0] = 1, h = 0 -> oor[1] = 0
        prob.evaluate(&mut ova, &mut oor, &mut scratch_g, &mut scratch_h, &[0.0, 0.0], &[], 1e-4, &mut args)
            .unwrap();
        assert_eq!(ova[0], 0.0);
        assert!((oor[0] - 1.0).abs() < 1e-12);
        assert_eq!(oor[1], 0.0);

        // Equality violated (x0 = 0.5, x1 = 0.8) -> h = -0.3 -> oor[1] = 0.3 - 1e-4
        prob.evaluate(&mut ova, &mut oor, &mut scratch_g, &mut scratch_h, &[0.5, 0.8], &[], 1e-4, &mut args)
            .unwrap();
        assert!((oor[1] - (0.3 - 1e-4)).abs() < 1e-12);
    }

    #[test]
    fn test_problem_new_mixed() {
        let prob = Problem::new(&[0.0], &[10.0], &[0, -5], &[5, 5], 2, 1, 0, |f, g, _h, x, y, _args: &mut NoArgs| {
            f[0] = x[0];
            f[1] = y[0] as f64;
            g[0] = (y[1] - 1) as f64;
            Ok(())
        })
        .unwrap();

        assert_eq!(prob.nf(), 2);
        assert_eq!(prob.ng(), 1);
        assert_eq!(prob.nh(), 0);
        assert_eq!(prob.nu(), 1);
        assert_eq!(prob.n_flt(), 1);
        assert_eq!(prob.n_int(), 2);
        assert_eq!(prob.del_int(), &[5, 10]);

        let mut ova = [0.0, 0.0];
        let mut oor = [0.0];
        let mut scratch_g = [0.0];
        let mut scratch_h = [];
        let mut args = 0u8;

        prob.evaluate(&mut ova, &mut oor, &mut scratch_g, &mut scratch_h, &[3.5], &[4, 0], 1e-4, &mut args)
            .unwrap();
        assert_eq!(ova[0], 3.5);
        assert_eq!(ova[1], 4.0);
        assert_eq!(oor[0], 1.0); // g[0] = -1 -> oor[0] = 1.0
    }

    #[test]
    fn test_problem_new_oor() {
        let prob = Problem::new_oor(&[0.0], &[1.0], &[0], &[1], 1, 2, |f, u, x, y, _args: &mut NoArgs| {
            f[0] = x[0] + y[0] as f64;
            u[0] = -0.5; // negative should be clamped to 0
            u[1] = 0.25;
            Ok(())
        })
        .unwrap();

        assert_eq!(prob.nu(), 2);
        let mut ova = [0.0];
        let mut oor = [0.0, 0.0];
        let mut scratch_g = [];
        let mut scratch_h = [];
        let mut args = 0u8;

        prob.evaluate(&mut ova, &mut oor, &mut scratch_g, &mut scratch_h, &[0.5], &[1], 1e-4, &mut args)
            .unwrap();
        assert_eq!(ova[0], 1.5);
        assert_eq!(oor[0], 0.0);
        assert_eq!(oor[1], 0.25);
    }

    #[test]
    fn test_problem_validation_errors() {
        // nf = 0
        let res = Problem::new_continuous(&[0.0], &[1.0], 0, 0, 0, |_f, _g, _h, _x, _args: &mut NoArgs| Ok(()));
        assert_eq!(res.err().unwrap(), "nf must be at least 1");

        // flt lengths mismatch
        let res = Problem::new_continuous(&[0.0, 1.0], &[1.0], 1, 0, 0, |_f, _g, _h, _x, _args: &mut NoArgs| Ok(()));
        assert_eq!(res.err().unwrap(), "flt_min and flt_max must have the same length");

        // int lengths mismatch
        let res = Problem::new(&[], &[], &[0], &[1, 2], 1, 0, 0, |_f, _g, _h, _x, _y, _args: &mut NoArgs| Ok(()));
        assert_eq!(res.err().unwrap(), "int_min and int_max must have the same length");

        // zero variables
        let res = Problem::new(&[], &[], &[], &[], 1, 0, 0, |_f, _g, _h, _x, _y, _args: &mut NoArgs| Ok(()));
        assert_eq!(res.err().unwrap(), "total number of variables (n_flt + n_int) must be at least 1");

        // non-finite bounds
        let res = Problem::new_continuous(&[f64::NAN], &[1.0], 1, 0, 0, |_f, _g, _h, _x, _args: &mut NoArgs| Ok(()));
        assert_eq!(res.err().unwrap(), "continuous variable bounds must be finite numbers");

        let res = Problem::new_continuous(&[0.0], &[f64::INFINITY], 1, 0, 0, |_f, _g, _h, _x, _args: &mut NoArgs| Ok(()));
        assert_eq!(res.err().unwrap(), "continuous variable bounds must be finite numbers");

        // min > max for continuous
        let res = Problem::new_continuous(&[2.0], &[1.0], 1, 0, 0, |_f, _g, _h, _x, _args: &mut NoArgs| Ok(()));
        assert_eq!(res.err().unwrap(), "continuous variable lower bound exceeds upper bound");

        // min > max for int
        let res = Problem::new(&[], &[], &[5], &[2], 1, 0, 0, |_f, _g, _h, _x, _y, _args: &mut NoArgs| Ok(()));
        assert_eq!(res.err().unwrap(), "discrete variable lower bound exceeds upper bound");
    }

    #[test]
    fn test_problem_nan_detection() {
        let prob = Problem::new_continuous(&[0.0], &[1.0], 1, 0, 0, |f, _g, _h, _x, _args: &mut NoArgs| {
            f[0] = f64::NAN;
            Ok(())
        })
        .unwrap();

        let mut ova = [0.0];
        let mut oor = [];
        let mut scratch_g = [];
        let mut scratch_h = [];
        let mut args = 0u8;
        let res = prob.evaluate(&mut ova, &mut oor, &mut scratch_g, &mut scratch_h, &[0.5], &[], 1e-4, &mut args);
        assert_eq!(res.unwrap_err(), "NaN detected in objective or constraint evaluation");
    }
}
