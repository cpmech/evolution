#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use evolution::{Config, Problem, Solver, calc_pareto_arc_length, calc_pareto_curve_error, calc_pareto_surface_error};
use std::f64::consts::PI;

// ============================================================================
// Group 2: Unconstrained Two-Objective (ZDT1..4, FON, ZDT6)
// ============================================================================

fn zdt1_problem<'a>() -> Problem<'a, ()> {
    const N: usize = 30;
    Problem::new_continuous(&[0.0; N], &[1.0; N], 2, 0, 0, |f, _g, _h, x, _args| {
        f[0] = x[0];
        let sum: f64 = x[1..].iter().sum();
        let c0 = 1.0 + 9.0 * sum / ((N - 1) as f64);
        f[1] = c0 * (1.0 - (f[0] / c0).sqrt());
        Ok(())
    })
    .unwrap()
}

fn zdt2_problem<'a>() -> Problem<'a, ()> {
    const N: usize = 30;
    Problem::new_continuous(&[0.0; N], &[1.0; N], 2, 0, 0, |f, _g, _h, x, _args| {
        f[0] = x[0];
        let sum: f64 = x[1..].iter().sum();
        let c0 = 1.0 + 9.0 * sum / ((N - 1) as f64);
        f[1] = c0 * (1.0 - (f[0] / c0).powi(2));
        Ok(())
    })
    .unwrap()
}

fn zdt3_problem<'a>() -> Problem<'a, ()> {
    const N: usize = 30;
    Problem::new_continuous(&[0.0; N], &[1.0; N], 2, 0, 0, |f, _g, _h, x, _args| {
        f[0] = x[0];
        let sum: f64 = x[1..].iter().sum();
        let c0 = 1.0 + 9.0 * sum / ((N - 1) as f64);
        let ratio = f[0] / c0;
        f[1] = c0 * (1.0 - ratio.sqrt() - ratio * (10.0 * PI * f[0]).sin());
        Ok(())
    })
    .unwrap()
}

fn zdt4_problem<'a>() -> Problem<'a, ()> {
    const N: usize = 10;
    let mut min = [-5.0; N];
    let mut max = [5.0; N];
    min[0] = 0.0;
    max[0] = 1.0;
    Problem::new_continuous(&min, &max, 2, 0, 0, |f, _g, _h, x, _args| {
        f[0] = x[0];
        let mut sum = 0.0;
        let omega = 4.0 * PI;
        for &xi in &x[1..] {
            sum += xi * xi - 10.0 * (omega * xi).cos();
        }
        let c0 = 1.0 + 10.0 * ((N - 1) as f64) + sum;
        f[1] = c0 * (1.0 - (f[0] / c0).sqrt());
        Ok(())
    })
    .unwrap()
}

fn fon_problem<'a>() -> Problem<'a, ()> {
    const N: usize = 10;
    let min = [-4.0; N];
    let max = [4.0; N];
    let coef = 1.0 / (N as f64).sqrt();
    Problem::new_continuous(&min, &max, 2, 0, 0, move |f, _g, _h, x, _args| {
        let mut sum0 = 0.0;
        let mut sum1 = 0.0;
        for &xi in x {
            sum0 += (xi - coef).powi(2);
            sum1 += (xi + coef).powi(2);
        }
        f[0] = 1.0 - (-sum0).exp();
        f[1] = 1.0 - (-sum1).exp();
        Ok(())
    })
    .unwrap()
}

fn zdt6_problem<'a>() -> Problem<'a, ()> {
    const N: usize = 10;
    Problem::new_continuous(&[0.0; N], &[1.0; N], 2, 0, 0, |f, _g, _h, x, _args| {
        f[0] = 1.0 - (-4.0 * x[0]).exp() * (6.0 * PI * x[0]).sin().powi(6);
        let sum: f64 = x[1..].iter().sum();
        let c0 = 1.0 + 9.0 * (sum / ((N - 1) as f64)).powf(0.25);
        f[1] = c0 * (1.0 - (f[0] / c0).powi(2));
        Ok(())
    })
    .unwrap()
}

#[test]
fn test_two_obj_zdt1() {
    let prob = zdt1_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(120).set_n_groups(3).set_t_max(200).set_seed(42);
    cfg.set_c_de(0.1).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 10);

    let err = calc_pareto_curve_error(solver.solutions(), |f0| 1.0 - f0.sqrt()).unwrap();
    assert!(err < 5e-3, "ZDT1 curve error = {}", err);

    let l_ref = 5.0_f64.sqrt() / 2.0 + (5.0_f64.sqrt() + 2.0).ln() / 4.0;
    let l_norm = calc_pareto_arc_length(solver.solutions(), l_ref, None).unwrap();
    assert!((l_norm - 1.0).abs() < 0.15, "ZDT1 arc length = {}", l_norm);
}

#[test]
fn test_two_obj_zdt2() {
    let prob = zdt2_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(120).set_n_groups(3).set_t_max(200).set_seed(42);
    cfg.set_c_de(0.1).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 10);

    let err = calc_pareto_curve_error(solver.solutions(), |f0| 1.0 - f0.powi(2)).unwrap();
    assert!(err < 5e-3, "ZDT2 curve error = {}", err);

    let l_ref = 5.0_f64.sqrt() / 2.0 + (5.0_f64.sqrt() + 2.0).ln() / 4.0;
    let l_norm = calc_pareto_arc_length(solver.solutions(), l_ref, None).unwrap();
    assert!((l_norm - 1.0).abs() < 0.15, "ZDT2 arc length = {}", l_norm);
}

#[test]
fn test_two_obj_zdt3() {
    let prob = zdt3_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(150).set_n_groups(3).set_t_max(250).set_seed(42);
    cfg.set_c_de(0.1).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 10);

    let err = calc_pareto_curve_error(solver.solutions(), |f0| 1.0 - f0.sqrt() - f0 * (10.0 * PI * f0).sin()).unwrap();
    assert!(err < 5e-3, "ZDT3 curve error = {}", err);

    let f0_ranges = [
        (1e-7, 0.083001534925223),
        (0.182228728029413, 0.257762363387862),
        (0.409313674808657, 0.453882104088830),
        (0.618396794416602, 0.652511703804663),
        (0.823331798326633, 0.851832865436414),
    ];
    let l_norm = calc_pareto_arc_length(solver.solutions(), 1.811, Some(&f0_ranges)).unwrap();
    assert!((l_norm - 1.0).abs() < 0.25, "ZDT3 arc length = {}", l_norm);
}

#[test]
fn test_two_obj_zdt4() {
    let prob = zdt4_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100).set_n_groups(2).set_t_max(500).set_dt_exc(Some(50)).set_seed(42);
    cfg.set_c_de(0.1).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible >= 5);

    let err = calc_pareto_curve_error(solver.solutions(), |f0| 1.0 - f0.sqrt()).unwrap();
    assert!(err < 5e-2, "ZDT4 curve error = {}", err);
}

#[test]
fn test_two_obj_fon() {
    let prob = fon_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100).set_n_groups(2).set_t_max(200).set_seed(42);
    cfg.set_c_de(0.8).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 5);

    let err = calc_pareto_curve_error(solver.solutions(), |f0| 1.0 - (-(2.0 - (-(1.0 - f0).ln()).sqrt()).powi(2)).exp()).unwrap();
    assert!(err < 5e-2, "FON curve error = {}", err);
}

#[test]
fn test_two_obj_zdt6() {
    let prob = zdt6_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100).set_n_groups(2).set_t_max(200).set_seed(42);
    cfg.set_c_de(0.1).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 5);

    let err = calc_pareto_curve_error(solver.solutions(), |f0| 1.0 - f0.powi(2)).unwrap();
    assert!(err < 5e-3, "ZDT6 curve error = {}", err);

    let l_norm = calc_pareto_arc_length(solver.solutions(), 1.184, None).unwrap();
    assert!((l_norm - 1.0).abs() < 0.20, "ZDT6 arc length = {}", l_norm);
}

// ============================================================================
// Group 3: Constrained Two-Objective (TNK, CTP1..8, Coelho 2-Bar Truss)
// ============================================================================

fn tnk_problem<'a>() -> Problem<'a, ()> {
    Problem::new_continuous(&[0.0, 0.0], &[PI, PI], 2, 2, 0, |f, g, _h, x, _args| {
        f[0] = x[0];
        f[1] = x[1];
        g[0] = x[0] * x[0] + x[1] * x[1] - 1.0 - 0.1 * (16.0 * x[0].atan2(x[1])).cos();
        g[1] = 0.5 - (x[0] - 0.5).powi(2) - (x[1] - 0.5).powi(2);
        Ok(())
    })
    .unwrap()
}

fn ctp_constraint(theta: f64, a: f64, b: f64, c: f64, d: f64, e: f64, f0: f64, f1: f64) -> f64 {
    let s_th = theta.sin();
    let c_th = theta.cos();
    let c1 = c_th * (f1 - e) - s_th * f0;
    let c2 = s_th * (f1 - e) + c_th * f0;
    let c3 = (b * PI * c2.powf(c)).sin();
    c1 - a * c3.abs().powf(d)
}

fn ctp_generator<'a>(theta: f64, a: f64, b: f64, c: f64, d: f64, e: f64) -> Problem<'a, ()> {
    const N: usize = 10;
    Problem::new_continuous(&[0.0; N], &[1.0; N], 2, 1, 0, move |f, g, _h, x, _args| {
        let mut c0 = 1.0;
        for &xi in &x[1..] {
            c0 += xi;
        }
        f[0] = x[0];
        f[1] = c0 * (1.0 - f[0] / c0);
        g[0] = ctp_constraint(theta, a, b, c, d, e, f[0], f[1]);
        Ok(())
    })
    .unwrap()
}

fn ctp1_problem<'a>() -> Problem<'a, ()> {
    const N: usize = 10;
    Problem::new_continuous(&[0.0; N], &[1.0; N], 2, 2, 0, |f, g, _h, x, _args| {
        let mut c0 = 1.0;
        for &xi in &x[1..] {
            c0 += xi;
        }
        f[0] = x[0];
        f[1] = c0 * (-x[0] / c0).exp();
        g[0] = f[1] - 0.858 * (-0.541 * f[0]).exp();
        g[1] = f[1] - 0.728 * (-0.295 * f[0]).exp();
        Ok(())
    })
    .unwrap()
}

fn ctp8_problem<'a>() -> Problem<'a, ()> {
    const N: usize = 10;
    let (th1, a1, b1, c1, d1, e1) = (0.1 * PI, 40.0, 0.5, 1.0, 2.0, -2.0);
    let (th2, a2, b2, c2, d2, e2) = (-0.05 * PI, 40.0, 2.0, 1.0, 6.0, 0.0);
    Problem::new_continuous(&[0.0; N], &[1.0; N], 2, 2, 0, move |f, g, _h, x, _args| {
        let mut c0 = 1.0;
        for &xi in &x[1..] {
            c0 += xi;
        }
        f[0] = x[0];
        f[1] = c0 * (1.0 - f[0] / c0);
        g[0] = ctp_constraint(th1, a1, b1, c1, d1, e1, f[0], f[1]);
        g[1] = ctp_constraint(th2, a2, b2, c2, d2, e2, f[0], f[1]);
        Ok(())
    })
    .unwrap()
}

fn coelho_problem<'a>() -> Problem<'a, ()> {
    let rho = 0.283;
    let height = 100.0;
    let load = 1.0e4;
    let modulus = 3.0e7;
    let sigma0 = 2.0e4;
    let tsq2 = 2.0 * 2.0_f64.sqrt();

    Problem::new_continuous(&[0.1, 0.5], &[2.25, 2.5], 2, 2, 0, move |f, g, _h, x, _args| {
        let x0 = x[0];
        let x1 = x[1];
        let term_sqrt = (1.0 + x0 * x0).sqrt();

        f[0] = 2.0 * rho * height * x1 * term_sqrt;
        f[1] = load * height * (1.0 + x0 * x0).powf(1.5) * (1.0 + x0.powi(4)).sqrt() / (tsq2 * modulus * x0 * x0 * x1);

        g[0] = sigma0 - load * (1.0 + x0) * term_sqrt / (tsq2 * x0 * x1);
        g[1] = sigma0 - load * (1.0 - x0) * term_sqrt / (tsq2 * x0 * x1);
        Ok(())
    })
    .unwrap()
}

#[test]
fn test_two_obj_tnk() {
    let prob = tnk_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100).set_n_groups(2).set_t_max(200).set_seed(42);
    cfg.set_c_de(0.1).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 5);

    let err = calc_pareto_surface_error(solver.solutions(), |ova| {
        (ova[0].powi(2) + ova[1].powi(2) - 1.0 - 0.1 * (16.0 * ova[0].atan2(ova[1])).cos()).abs()
    })
    .unwrap();
    assert!(err < 0.05, "TNK surface error = {}", err);
}

#[test]
fn test_two_obj_ctp1() {
    let prob = ctp1_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100).set_n_groups(2).set_t_max(200).set_seed(42);
    cfg.set_c_de(0.1).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 5);

    let a0 = 0.858_f64;
    let b0 = 0.541_f64;
    let a1 = 0.728_f64;
    let b1 = 0.295_f64;
    let f0a = a0.ln() / (b0 - 1.0);
    let f0b = (a0 / a1).ln() / (b0 - b1);

    let err = calc_pareto_surface_error(solver.solutions(), |ova| {
        let f0 = ova[0];
        let f1 = ova[1];
        if f0 < f0a {
            f1 - (-f0).exp()
        } else if f0 < f0b {
            f1 - a0 * (-b0 * f0).exp()
        } else {
            f1 - a1 * (-b1 * f0).exp()
        }
    })
    .unwrap();
    assert!(err < 0.05, "CTP1 surface error = {}", err);
}

#[test]
fn test_two_obj_ctp2_to_7() {
    let cases = [
        ("CTP2", -0.2 * PI, 0.2, 10.0, 1.0, 6.0, 1.0, true),
        ("CTP3", -0.2 * PI, 0.1, 10.0, 1.0, 0.5, 1.0, true),
        ("CTP4", -0.2 * PI, 0.75, 10.0, 1.0, 0.5, 1.0, true),
        ("CTP5", -0.2 * PI, 0.1, 10.0, 2.0, 0.5, 1.0, true),
        ("CTP6", 0.1 * PI, 40.0, 0.5, 1.0, 2.0, -2.0, true),
        ("CTP7", -0.05 * PI, 40.0, 5.0, 1.0, 6.0, 0.0, false),
    ];

    for (name, th, a, b, c, d, e, use_c) in cases {
        let prob = ctp_generator(th, a, b, c, d, e);
        let mut cfg = Config::new();
        cfg.set_n_sol(100).set_n_groups(2).set_t_max(200).set_seed(42);
        cfg.set_c_de(0.1).unwrap();
        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args = ();
        let stats = solver.solve(&mut args, None).unwrap();
        assert!(stats.n_rank0_feasible > 5, "{} failed rank-0 feasibility", name);

        let err = calc_pareto_surface_error(solver.solutions(), |ova| {
            if use_c {
                ctp_constraint(th, a, b, c, d, e, ova[0], ova[1]).abs()
            } else {
                (ova[1] - (1.0 - ova[0])).abs()
            }
        })
        .unwrap();
        assert!(err < 0.25, "{} surface error = {}", name, err);
    }
}

#[test]
fn test_two_obj_ctp8() {
    let prob = ctp8_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(100).set_n_groups(2).set_t_max(200).set_seed(42);
    cfg.set_c_de(0.1).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 5);

    let (th1, a1, b1, c1, d1, e1) = (0.1 * PI, 40.0, 0.5, 1.0, 2.0, -2.0);
    let err = calc_pareto_surface_error(solver.solutions(), |ova| ctp_constraint(th1, a1, b1, c1, d1, e1, ova[0], ova[1]).abs()).unwrap();
    assert!(err < 0.25, "CTP8 surface error = {}", err);
}

#[test]
fn test_two_obj_coelho() {
    let data_str = include_str!("../data/coelho-fig1.6.dat");
    let mut ref_pts: Vec<(f64, f64)> = Vec::new();
    for line in data_str.lines().skip(1) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 2 {
            let f0: f64 = parts[0].parse().unwrap();
            let f1: f64 = parts[1].parse().unwrap();
            ref_pts.push((f0, f1));
        }
    }
    assert!(!ref_pts.is_empty());

    let prob = coelho_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(60).set_n_groups(2).set_t_max(150).set_seed(42);
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_rank0_feasible > 5);

    // Calculate RMS error to nearest reference Pareto point
    let err = calc_pareto_surface_error(solver.solutions(), |ova| {
        let (f0, f1) = (ova[0], ova[1]);
        let mut min_d = f64::MAX;
        for &(r0, r1) in &ref_pts {
            let d = ((f0 - r0).powi(2) + (f1 - r1).powi(2)).sqrt();
            if d < min_d {
                min_d = d;
            }
        }
        min_d
    })
    .unwrap();
    assert!(err < 2.0, "Coelho distance error = {}", err);
}
