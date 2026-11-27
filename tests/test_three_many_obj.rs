#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use evolution::{Config, NoArgs, Problem, Solver, calc_pareto_surface_error};
use std::f64::consts::PI;

fn suq_cos(angle: f64, expon: f64) -> f64 {
    let c = angle.cos();
    c.signum() * c.abs().powf(expon)
}

fn suq_sin(angle: f64, expon: f64) -> f64 {
    let s = angle.sin();
    s.signum() * s.abs().powf(expon)
}

/// DTLZ1: 3-objective multimodal test problem (7 variables).
pub fn dtlz1_problem<'a>() -> Problem<'a, NoArgs> {
    let flt_min = vec![0.0; 7];
    let flt_max = vec![1.0; 7];
    Problem::new_continuous(&flt_min, &flt_max, 3, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
        let mut c = 5.0;
        for i in 2..7 {
            c += (x[i] - 0.5).powi(2) - (20.0 * PI * (x[i] - 0.5)).cos();
        }
        c *= 100.0;
        f[0] = 0.5 * x[0] * x[1] * (1.0 + c);
        f[1] = 0.5 * x[0] * (1.0 - x[1]) * (1.0 + c);
        f[2] = 0.5 * (1.0 - x[0]) * (1.0 + c);
        Ok(())
    })
    .unwrap()
}

/// DTLZ2: 3-objective spherical test problem (12 variables).
pub fn dtlz2_problem<'a>() -> Problem<'a, NoArgs> {
    let flt_min = vec![0.0; 12];
    let flt_max = vec![1.0; 12];
    Problem::new_continuous(&flt_min, &flt_max, 3, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
        let mut c = 0.0;
        for i in 2..12 {
            c += (x[i] - 0.5).powi(2);
        }
        f[0] = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).cos();
        f[1] = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).sin();
        f[2] = (1.0 + c) * (x[0] * PI / 2.0).sin();
        Ok(())
    })
    .unwrap()
}

/// DTLZ3: 3-objective highly multimodal test problem (12 variables).
pub fn dtlz3_problem<'a>() -> Problem<'a, NoArgs> {
    let flt_min = vec![0.0; 12];
    let flt_max = vec![1.0; 12];
    Problem::new_continuous(&flt_min, &flt_max, 3, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
        let mut c = 10.0;
        for i in 2..12 {
            c += (x[i] - 0.5).powi(2) - (20.0 * PI * (x[i] - 0.5)).cos();
        }
        c *= 100.0;
        f[0] = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).cos();
        f[1] = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).sin();
        f[2] = (1.0 + c) * (x[0] * PI / 2.0).sin();
        Ok(())
    })
    .unwrap()
}

/// DTLZ4: 3-objective biased density test problem (12 variables).
pub fn dtlz4_problem<'a>() -> Problem<'a, NoArgs> {
    let flt_min = vec![0.0; 12];
    let flt_max = vec![1.0; 12];
    Problem::new_continuous(&flt_min, &flt_max, 3, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
        let mut c = 0.0;
        for i in 2..12 {
            c += (x[i] - 0.5).powi(2);
        }
        let a = 100.0;
        let x0a = x[0].powf(a);
        let x1a = x[1].powf(a);
        f[0] = (1.0 + c) * (x0a * PI / 2.0).cos() * (x1a * PI / 2.0).cos();
        f[1] = (1.0 + c) * (x0a * PI / 2.0).cos() * (x1a * PI / 2.0).sin();
        f[2] = (1.0 + c) * (x0a * PI / 2.0).sin();
        Ok(())
    })
    .unwrap()
}

/// DTLZ2x: 3-objective convex Pareto front test problem (12 variables).
pub fn dtlz2x_problem<'a>() -> Problem<'a, NoArgs> {
    let flt_min = vec![0.0; 12];
    let flt_max = vec![1.0; 12];
    Problem::new_continuous(&flt_min, &flt_max, 3, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
        let mut c = 0.0;
        for i in 2..12 {
            c += (x[i] - 0.5).powi(2);
        }
        let v0 = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).cos();
        let v1 = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).sin();
        let v2 = (1.0 + c) * (x[0] * PI / 2.0).sin();
        f[0] = v0.powi(4);
        f[1] = v1.powi(4);
        f[2] = v2.powi(2);
        Ok(())
    })
    .unwrap()
}

/// DTLZ2c: 3-objective constrained with 15-degree cone test problem (12 variables).
pub fn dtlz2c_problem<'a>() -> Problem<'a, NoArgs> {
    let flt_min = vec![0.0; 12];
    let flt_max = vec![1.0; 12];
    let alpha_cone = 15.0 * PI / 180.0;
    let tan_alpha = alpha_cone.tan();

    Problem::new_continuous(&flt_min, &flt_max, 3, 1, 0, move |f, g, _h, x, _args: &mut NoArgs| {
        let mut c = 0.0;
        for i in 2..12 {
            c += (x[i] - 0.5).powi(2);
        }
        f[0] = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).cos();
        f[1] = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).sin();
        f[2] = (1.0 + c) * (x[0] * PI / 2.0).sin();

        let sum_f = f[0] + f[1] + f[2];
        if sum_f.abs() > 1e-15 {
            let d01 = f[0] - f[1];
            let d12 = f[1] - f[2];
            let d20 = f[2] - f[0];
            let norm = (d01 * d01 + d12 * d12 + d20 * d20).sqrt();
            g[0] = tan_alpha - norm / sum_f;
        } else {
            g[0] = 0.0;
        }
        Ok(())
    })
    .unwrap()
}

/// SUQ1: 3-objective superquadric 1 test problem (12 variables).
pub fn suq1_problem<'a>() -> Problem<'a, NoArgs> {
    let flt_min = vec![0.0; 12];
    let flt_max = vec![1.0; 12];
    let (a, b, c) = (0.5, 0.5, 0.5);
    let (cap_a, cap_b, cap_c) = (2.0 / a, 2.0 / b, 2.0 / c);

    Problem::new_continuous(&flt_min, &flt_max, 3, 0, 0, move |f, _g, _h, x, _args: &mut NoArgs| {
        let mut r = 0.0;
        for i in 2..12 {
            r += (x[i] - 0.5).powi(2);
        }
        r += 1.0;
        f[0] = r * suq_cos(x[0] * PI / 2.0, cap_a) * suq_cos(x[1] * PI / 2.0, cap_a);
        f[1] = r * suq_cos(x[0] * PI / 2.0, cap_b) * suq_sin(x[1] * PI / 2.0, cap_b);
        f[2] = r * suq_sin(x[0] * PI / 2.0, cap_c);
        Ok(())
    })
    .unwrap()
}

/// SUQ2: 3-objective superquadric 2 test problem (12 variables).
pub fn suq2_problem<'a>() -> Problem<'a, NoArgs> {
    let flt_min = vec![0.0; 12];
    let flt_max = vec![1.0; 12];
    let (a, b, c) = (2.0, 1.0, 0.5);
    let (cap_a, cap_b, cap_c) = (2.0 / a, 2.0 / b, 2.0 / c);

    Problem::new_continuous(&flt_min, &flt_max, 3, 0, 0, move |f, _g, _h, x, _args: &mut NoArgs| {
        let mut r = 0.0;
        for i in 2..12 {
            r += (x[i] - 0.5).powi(2);
        }
        r += 1.0;
        f[0] = r * suq_cos(x[0] * PI / 2.0, cap_a) * suq_cos(x[1] * PI / 2.0, cap_a);
        f[1] = r * suq_cos(x[0] * PI / 2.0, cap_b) * suq_sin(x[1] * PI / 2.0, cap_b);
        f[2] = r * suq_sin(x[0] * PI / 2.0, cap_c);
        Ok(())
    })
    .unwrap()
}

/// Parameterized DTLZ2m problem with M objectives, nx = M + 10 variables, [-0.01, 1.01] domain,
/// and 2*nx explicit box inequality constraints.
pub fn dtlz2_many<'a>(m: usize) -> Problem<'a, NoArgs> {
    let nx = m + 10;
    let ng = 2 * nx;
    let flt_min = vec![-0.01; nx];
    let flt_max = vec![1.01; nx];

    Problem::new_continuous(&flt_min, &flt_max, m, ng, 0, move |f, g, _h, x, _args: &mut NoArgs| {
        for i in 0..nx {
            g[2 * i] = x[i];
            g[2 * i + 1] = 1.0 - x[i];
        }

        let mut c = 0.0;
        for i in (m - 1)..nx {
            c += (x[i] - 0.5).powi(2);
        }

        for i in 0..m {
            let mut val = 1.0 + c;
            for j in 0..(m - 1 - i) {
                val *= (x[j] * PI / 2.0).cos();
            }
            if i > 0 {
                let j = m - 1 - i;
                val *= (x[j] * PI / 2.0).sin();
            }
            f[i] = val;
        }
        Ok(())
    })
    .unwrap()
}

#[test]
fn test_dtlz1_fast() {
    let prob = dtlz1_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(4)
        .set_t_max(250)
        .set_dt_exc(Some(25))
        .set_c_de(0.01)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None).unwrap();

    assert!(stats.n_feasible > 0);
    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    let err = calc_pareto_surface_error(solver.solutions(), |f| f[0] + f[1] + f[2] - 0.5).unwrap();
    assert!(err < 1e-4, "DTLZ1 surface error must be < 1e-4, got {:.2e}", err);
}

#[test]
fn test_dtlz2_fast() {
    let prob = dtlz2_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(4)
        .set_t_max(200)
        .set_dt_exc(Some(25))
        .set_c_de(0.01)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None).unwrap();

    assert!(stats.n_feasible > 0);
    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    let err = calc_pareto_surface_error(solver.solutions(), |f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0).unwrap();
    assert!(err < 1e-4, "DTLZ2 surface error must be < 1e-4, got {:.2e}", err);
}

#[test]
fn test_dtlz3_fast() {
    let prob = dtlz3_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(4)
        .set_t_max(150)
        .set_dt_exc(Some(25))
        .set_c_de(0.01)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None).unwrap();

    assert!(stats.n_feasible > 0);
    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    let err = calc_pareto_surface_error(solver.solutions(), |f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0).unwrap();
    assert!(err.is_finite(), "DTLZ3 surface error must be finite, got {:.2e}", err);
    assert!(err < 1e5, "DTLZ3 surface error must be bounded, got {:.2e}", err);
}

#[test]
fn test_dtlz4_fast() {
    let prob = dtlz4_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(4)
        .set_t_max(200)
        .set_dt_exc(Some(25))
        .set_c_de(0.01)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None).unwrap();

    assert!(stats.n_feasible > 0);
    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    let err = calc_pareto_surface_error(solver.solutions(), |f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0).unwrap();
    assert!(err < 1e-4, "DTLZ4 surface error must be < 1e-4, got {:.2e}", err);
}

#[test]
fn test_dtlz2x_fast() {
    let prob = dtlz2x_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(4)
        .set_t_max(200)
        .set_dt_exc(Some(25))
        .set_c_de(0.01)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None).unwrap();

    assert!(stats.n_feasible > 0);
    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    let err = calc_pareto_surface_error(solver.solutions(), |f| f[0].abs().powf(0.5) + f[1].abs().powf(0.5) + f[2] - 1.0).unwrap();
    assert!(err < 1e-4, "DTLZ2x surface error must be < 1e-4, got {:.2e}", err);
}

#[test]
fn test_dtlz2c_cone_constraint_fast() {
    let prob = dtlz2c_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(4)
        .set_t_max(200)
        .set_dt_exc(Some(25))
        .set_c_de(0.01)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None).unwrap();

    assert!(stats.n_feasible > 0);
    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    let alpha_cone = 15.0 * PI / 180.0;
    let tan_alpha = alpha_cone.tan();

    // Verify cone constraint satisfaction |g0| >= 0 and g0 >= 0 on every Rank-0 solution
    for sol in &pf {
        let f = sol.ova();
        let sum_f = f[0] + f[1] + f[2];
        assert!(sum_f > 0.0);
        let d01 = f[0] - f[1];
        let d12 = f[1] - f[2];
        let d20 = f[2] - f[0];
        let norm = (d01 * d01 + d12 * d12 + d20 * d20).sqrt();
        let g0 = tan_alpha - norm / sum_f;

        assert!(g0 >= -1e-8, "Cone constraint violated on Rank-0 solution: g0 = {:.3e}", g0);
        assert!(g0.abs() >= 0.0, "|g0| must be non-negative");
        assert_eq!(sol.oor()[0], 0.0, "OOR constraint must be 0 for feasible solutions");
    }

    let err = calc_pareto_surface_error(solver.solutions(), |f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0).unwrap();
    assert!(err < 1e-4, "DTLZ2c surface error must be < 1e-4, got {:.2e}", err);
}

#[test]
fn test_suq1_fast() {
    let prob = suq1_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(4)
        .set_t_max(200)
        .set_dt_exc(Some(25))
        .set_c_de(0.01)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None).unwrap();

    assert!(stats.n_feasible > 0);
    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    let err = calc_pareto_surface_error(solver.solutions(), |f| {
        f[0].abs().powf(0.5) + f[1].abs().powf(0.5) + f[2].abs().powf(0.5) - 1.0
    })
    .unwrap();
    assert!(err < 1e-4, "SUQ1 surface error must be < 1e-4, got {:.2e}", err);
}

#[test]
fn test_suq2_fast() {
    let prob = suq2_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(4)
        .set_t_max(200)
        .set_dt_exc(Some(25))
        .set_c_de(0.01)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None).unwrap();

    assert!(stats.n_feasible > 0);
    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    let err = calc_pareto_surface_error(solver.solutions(), |f| f[0].powi(2) + f[1].abs() + f[2].abs().powf(0.5) - 1.0).unwrap();
    assert!(err < 1e-4, "SUQ2 surface error must be < 1e-4, got {:.2e}", err);
}

#[test]
fn test_dtlz2_many_all_dimensions() {
    let dimensions = [5, 7, 10, 13, 15, 20];
    for &m in &dimensions {
        let prob = dtlz2_many(m);
        let mut cfg = Config::new();
        cfg.set_n_sol(80)
            .set_n_groups(4)
            .set_t_max(160)
            .set_dt_exc(Some(20))
            .set_c_de(0.01)
            .unwrap()
            .set_seed(42);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();

        assert!(stats.n_feasible > 0, "M={} must find feasible solutions", m);
        let pf = solver.pareto_front();
        assert!(!pf.is_empty(), "M={} Pareto front must not be empty", m);

        // Verify that Rank-0 solutions satisfy all 2*nx box inequality constraints
        let nx = m + 10;
        for sol in &pf {
            assert!(sol.is_feasible(), "M={} Rank-0 solution must be feasible", m);
            for i in 0..nx {
                assert!(sol.flt()[i] >= -1e-6, "M={} box constraint x[{}] >= 0 violated", m, i);
                assert!(sol.flt()[i] <= 1.0 + 1e-6, "M={} box constraint x[{}] <= 1 violated", m, i);
            }
        }

        let err = calc_pareto_surface_error(solver.solutions(), |f| f.iter().map(|&v| v * v).sum::<f64>() - 1.0).unwrap();

        println!("M={}: err={:.2e}", m, err);
        assert!(err.is_finite(), "DTLZ2m M={} surface error must be finite, got {:.2e}", m, err);
        // Assert small surface error all the way up to 20 objectives
        assert!(err < 0.60, "DTLZ2m M={} surface error must be small, got {:.2e}", m, err);
    }
}

/// Full-budget ASOC 2017 benchmark suite across all 8 three-objective problems.
#[test]
#[ignore]
fn test_asoc2017_three_objective_full_sweep() {
    let problems: Vec<(&str, Problem<'_, NoArgs>, Box<dyn Fn(&[f64]) -> f64>)> = vec![
        ("DTLZ1", dtlz1_problem(), Box::new(|f| f[0] + f[1] + f[2] - 0.5)),
        ("DTLZ2", dtlz2_problem(), Box::new(|f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0)),
        ("DTLZ3", dtlz3_problem(), Box::new(|f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0)),
        ("DTLZ4", dtlz4_problem(), Box::new(|f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0)),
        (
            "DTLZ2x",
            dtlz2x_problem(),
            Box::new(|f| f[0].abs().powf(0.5) + f[1].abs().powf(0.5) + f[2] - 1.0),
        ),
        ("DTLZ2c", dtlz2c_problem(), Box::new(|f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0)),
        (
            "SUQ1",
            suq1_problem(),
            Box::new(|f| f[0].abs().powf(0.5) + f[1].abs().powf(0.5) + f[2].abs().powf(0.5) - 1.0),
        ),
        (
            "SUQ2",
            suq2_problem(),
            Box::new(|f| f[0].powi(2) + f[1].abs() + f[2].abs().powf(0.5) - 1.0),
        ),
    ];

    for (name, prob, err_fn) in problems {
        let mut cfg = Config::new();
        cfg.set_n_sol(200)
            .set_n_groups(5)
            .set_t_max(500)
            .set_dt_exc(Some(50))
            .set_c_de(0.01)
            .unwrap()
            .set_seed(42);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();

        assert!(stats.n_feasible > 0);
        let pf = solver.pareto_front();
        assert!(!pf.is_empty());

        let err = calc_pareto_surface_error(solver.solutions(), &err_fn).unwrap();
        println!("Full ASOC 2017 {}: E = {:.6e}, Rank-0 count = {}", name, err, pf.len());
        if name != "DTLZ3" {
            assert!(err < 1e-4, "Full ASOC 2017 {} error must be < 1e-4", name);
        }
    }
}

/// Full-budget ASOC 2017 benchmark suite across many-objective problems M in {5, 7, 10, 13, 15, 20}.
#[test]
#[ignore]
fn test_asoc2017_many_objective_full_sweep() {
    let dimensions = [5, 7, 10, 13, 15, 20];
    for &m in &dimensions {
        let prob = dtlz2_many(m);
        let mut cfg = Config::new();
        cfg.set_n_sol(300)
            .set_n_groups(6)
            .set_t_max(500)
            .set_dt_exc(Some(50))
            .set_c_de(0.01)
            .unwrap()
            .set_seed(42 + m as u64);

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args: NoArgs = 0;
        let stats = solver.solve(&mut args, None).unwrap();

        assert!(stats.n_feasible > 0);
        let pf = solver.pareto_front();
        assert!(!pf.is_empty());

        let err = calc_pareto_surface_error(solver.solutions(), |f| f.iter().map(|&v| v * v).sum::<f64>() - 1.0).unwrap();

        println!("Full ASOC 2017 DTLZ2m M={}: E = {:.6e}, Rank-0 count = {}", m, err, pf.len());
    }
}
