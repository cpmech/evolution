#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use evolution::{Config, Problem, Solver};

fn p1_eval(f: &mut [f64], g: &mut [f64], _h: &mut [f64], x: &[f64]) {
    f[0] = (x[0] * x[0] + x[1] - 11.0).powi(2) + (x[0] + x[1] * x[1] - 7.0).powi(2);
    g[0] = 4.84 - (x[0] - 0.05).powi(2) - (x[1] - 2.5).powi(2);
    g[1] = x[0] * x[0] + (x[1] - 2.5).powi(2) - 4.84;
}

fn p1_problem<'a>() -> Problem<'a, ()> {
    Problem::new_continuous(&[0.0, 0.0], &[6.0, 6.0], 1, 2, 0, |f, g, h, x, _args| {
        p1_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

fn p2_eval(f: &mut [f64], g: &mut [f64], _h: &mut [f64], x: &[f64]) {
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    for i in 0..4 {
        s1 += x[i];
        s2 += x[i] * x[i];
    }
    let mut s3 = 0.0;
    for i in 4..13 {
        s3 += x[i];
    }
    f[0] = 5.0 * (s1 - s2) - s3;

    g[0] = 10.0 - 2.0 * x[0] - 2.0 * x[1] - x[9] - x[10];
    g[1] = 10.0 - 2.0 * x[0] - 2.0 * x[2] - x[9] - x[11];
    g[2] = 10.0 - 2.0 * x[1] - 2.0 * x[2] - x[10] - x[11];
    g[3] = 8.0 * x[0] - x[9];
    g[4] = 8.0 * x[1] - x[10];
    g[5] = 8.0 * x[2] - x[11];
    g[6] = 2.0 * x[3] + x[4] - x[9];
    g[7] = 2.0 * x[5] + x[6] - x[10];
    g[8] = 2.0 * x[7] + x[8] - x[11];

    for i in 0..9 {
        g[9 + i] = x[i];
        g[18 + i] = 1.0 - x[i];
    }
    for i in 0..3 {
        g[27 + i] = x[9 + i];
        g[30 + i] = 100.0 - x[9 + i];
    }
    g[33] = x[12];
    g[34] = 1.0 - x[12];
}

fn p2_problem<'a>() -> Problem<'a, ()> {
    let mut min = vec![-0.5; 13];
    let mut max = vec![1.5; 13];
    for i in 9..12 {
        min[i] = -1.0;
        max[i] = 101.0;
    }
    Problem::new_continuous(&min, &max, 1, 35, 0, |f, g, h, x, _args| {
        p2_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

fn p3_eval(f: &mut [f64], g: &mut [f64], _h: &mut [f64], x: &[f64]) {
    let c0 = 85.334407 + 0.0056858 * x[1] * x[4] + 0.0006262 * x[0] * x[3] - 0.0022053 * x[2] * x[4];
    let c1 = 80.51249 + 0.0071317 * x[1] * x[4] + 0.0029955 * x[0] * x[1] + 0.0021813 * x[2] * x[2];
    let c2 = 9.300961 + 0.0047026 * x[2] * x[4] + 0.0012547 * x[0] * x[2] + 0.0019085 * x[2] * x[3];

    f[0] = 5.3578547 * x[2] * x[2] + 0.8356891 * x[0] * x[4] + 37.293239 * x[0] - 40792.141;

    g[0] = c0;
    g[1] = 92.0 - c0;
    g[2] = c1 - 90.0;
    g[3] = 110.0 - c1;
    g[4] = c2 - 20.0;
    g[5] = 25.0 - c2;
}

fn p3_problem<'a>() -> Problem<'a, ()> {
    let min = [78.0, 33.0, 27.0, 27.0, 27.0];
    let max = [102.0, 45.0, 45.0, 45.0, 45.0];
    Problem::new_continuous(&min, &max, 1, 6, 0, |f, g, h, x, _args| {
        p3_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

fn p4_eval(f: &mut [f64], g: &mut [f64], _h: &mut [f64], x: &[f64]) {
    const ACF: [f64; 17] = [
        0.0, 17.505, 11.275, 214.228, 7.458, 0.961, 1.612, 0.146, 107.99, 922.693, 926.832, 18.766, 1072.163, 8961.448, 0.063, 71084.33, 2802713.0,
    ];
    const BCF: [f64; 17] = [
        0.0, 1053.6667, 35.03, 665.585, 584.463, 265.916, 7.046, 0.222, 273.366, 1286.105, 1444.046, 537.141, 3247.039, 26844.086, 0.386, 140000.0,
        12146108.0,
    ];

    let mut c = [0.0; 17];
    let mut y = [0.0; 17];

    y[0] = x[1] + x[2] + 41.6;
    c[0] = 0.024 * x[3] - 4.62;
    y[1] = 12.5 / c[0] + 12.0;
    c[1] = 0.0003535 * x[0] * x[0] + 0.5311 * x[0] + 0.08705 * y[1] * x[0];
    c[2] = 0.052 * x[0] + 78.0 + 0.002377 * y[1] * x[0];
    y[2] = c[1] / c[2];
    y[3] = 19.0 * y[2];
    c[3] = 0.04782 * (x[0] - y[2]) + 0.1956 * (x[0] - y[2]).powi(2) / x[1] + 0.6376 * y[3] + 1.594 * y[2];
    c[4] = 100.0 * x[1];
    c[5] = x[0] - y[2] - y[3];
    c[6] = 0.95 - c[3] / c[4];
    y[4] = c[5] * c[6];
    y[5] = x[0] - y[4] - y[3] - y[2];
    c[7] = 0.995 * (y[3] + y[4]);
    y[6] = c[7] / y[0];
    y[7] = c[7] / 3798.0;
    c[8] = y[6] - 0.0663 * y[6] / y[7] - 0.3153;
    y[8] = 96.82 / c[8] + 0.321 * y[0];
    y[9] = 1.29 * y[4] + 1.258 * y[3] + 2.29 * y[2] + 1.71 * y[5];
    y[10] = 1.71 * x[0] - 0.452 * y[3] + 0.58 * y[2];
    c[9] = 12.3 / 752.3;
    c[10] = 1.75 * y[1] * 0.995 * x[0];
    c[11] = 0.995 * y[9] + 1998.0;
    y[11] = c[9] * x[0] + c[10] / c[11];
    y[12] = c[11] - 1.75 * y[1];
    y[13] = 3623.0 + 64.4 * x[1] + 58.4 * x[2] + 146312.0 / (y[8] + x[4]);
    c[12] = 0.995 * y[9] + 60.8 * x[1] + 48.0 * x[3] - 0.1121 * y[13] - 5095.0;
    y[14] = y[12] / c[12];
    y[15] = 148000.0 - 331000.0 * y[14] + 40.0 * y[12] - 61.0 * y[14] * y[12];
    c[13] = 2324.0 * y[9] - 28740000.0 * y[1];
    y[16] = 14130000.0 - 1328.0 * y[9] - 531.0 * y[10] + c[13] / c[11];
    c[14] = y[12] / y[14] - y[12] / 0.52;
    c[15] = 1.104 - 0.72 * y[14];
    let c16 = y[8] + x[4];

    f[0] = -5.843e-7 * y[16]
        + 1.17e-4 * y[13]
        + 2.358e-5 * y[12]
        + 1.502e-6 * y[15]
        + 0.0321 * y[11]
        + 0.004324 * y[4]
        + 1.0e-4 * c[14] / c[15]
        + 37.48 * y[1] / c[11]
        + 0.1365;

    g[0] = 1.5 * x[1] - x[2];
    g[1] = y[0] - 213.1;
    g[2] = 405.23 - y[0];
    for i in 1..17 {
        g[i + 2] = y[i] - ACF[i];
        g[i + 18] = BCF[i] - y[i];
    }
    g[35] = y[3] - (0.28 / 0.72) * y[4];
    g[36] = 21.0 - 3496.0 * y[1] / c[11];
    g[37] = 62212.0 / c16 - 110.6 - y[0];
}

fn p4_problem<'a>() -> Problem<'a, ()> {
    let min = [704.4148, 68.6, 0.0, 193.0, 25.0];
    let max = [906.3855, 288.88, 134.75, 287.0966, 84.1988];
    Problem::new_continuous(&min, &max, 1, 38, 0, |f, g, h, x, _args| {
        p4_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

fn p5_eval(f: &mut [f64], g: &mut [f64], _h: &mut [f64], x: &[f64]) {
    let force = 6000.0;
    let tau_d = 13600.0;
    let c0 = x[0] * x[0] * x[1] * x[1];
    let c1 = x[1] * x[1] + 3.0 * (x[0] + x[2]).powi(2);

    f[0] = 1.10471 * x[0] * x[0] * x[1] + 0.04811 * x[2] * x[3] * (14.0 + x[1]);

    g[0] = (tau_d / force)
        - (1.0 / (2.0 * c0)
            + 3.0 * (28.0 + x[1]) / (x[0] * x[0] * x[1] * c1)
            + 4.5 * (28.0 + x[1]).powi(2) * (x[1] * x[1] + (x[0] + x[2]).powi(2)) / (c0 * c1 * c1))
            .sqrt();
    g[1] = x[2] * x[2] * x[3] - 12.8;
    g[2] = x[3] - x[0];
    g[3] = x[2] * x[3].powi(3) * (1.0 - 0.02823 * x[2]) - 0.09267;
    g[4] = x[2].powi(3) * x[3] - 8.7808;
}

fn p5_problem<'a>() -> Problem<'a, ()> {
    let min = [0.125, 0.0, 0.0, 0.125];
    let max = [10.0, 10.0, 10.0, 10.0];
    Problem::new_continuous(&min, &max, 1, 5, 0, |f, g, h, x, _args| {
        p5_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

fn p6_eval(f: &mut [f64], g: &mut [f64], _h: &mut [f64], x: &[f64]) {
    f[0] = (x[0] - 10.0).powi(2)
        + 5.0 * (x[1] - 12.0).powi(2)
        + x[2].powi(4)
        + 3.0 * (x[3] - 11.0).powi(2)
        + 10.0 * x[4].powi(6)
        + 7.0 * x[5].powi(2)
        + x[6].powi(4)
        - 4.0 * x[5] * x[6]
        - 10.0 * x[5]
        - 8.0 * x[6];

    g[0] = 127.0 - 2.0 * x[0].powi(2) - 3.0 * x[1].powi(4) - x[2] - 4.0 * x[3].powi(2) - 5.0 * x[4];
    g[1] = 282.0 - 7.0 * x[0] - 3.0 * x[1] - 10.0 * x[2].powi(2) - x[3] + x[4];
    g[2] = 196.0 - 23.0 * x[0] - x[1].powi(2) - 6.0 * x[5].powi(2) + 8.0 * x[6];
    g[3] = -4.0 * x[0].powi(2) - x[1].powi(2) + 3.0 * x[0] * x[1] - 2.0 * x[2].powi(2) - 5.0 * x[5] + 11.0 * x[6];
}

fn p6_problem<'a>() -> Problem<'a, ()> {
    let min = [-10.0; 7];
    let max = [10.0; 7];
    Problem::new_continuous(&min, &max, 1, 4, 0, |f, g, h, x, _args| {
        p6_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

fn p7_eval(f: &mut [f64], g: &mut [f64], _h: &mut [f64], x: &[f64]) {
    f[0] = x[0].powi(2) + x[1].powi(2) + x[0] * x[1] - 14.0 * x[0] - 16.0 * x[1]
        + (x[2] - 10.0).powi(2)
        + 4.0 * (x[3] - 5.0).powi(2)
        + (x[4] - 3.0).powi(2)
        + 2.0 * (x[5] - 1.0).powi(2)
        + 5.0 * x[6].powi(2)
        + 7.0 * (x[7] - 11.0).powi(2)
        + 2.0 * (x[8] - 10.0).powi(2)
        + (x[9] - 7.0).powi(2)
        + 45.0;

    g[0] = 105.0 - 4.0 * x[0] - 5.0 * x[1] + 3.0 * x[6] - 9.0 * x[7];
    g[1] = -10.0 * x[0] + 8.0 * x[1] + 17.0 * x[6] - 2.0 * x[7];
    g[2] = 8.0 * x[0] - 2.0 * x[1] - 5.0 * x[8] + 2.0 * x[9] + 12.0;
    g[3] = -3.0 * (x[0] - 2.0).powi(2) - 4.0 * (x[1] - 3.0).powi(2) - 2.0 * x[2].powi(2) + 7.0 * x[3] + 120.0;
    g[4] = -5.0 * x[0].powi(2) - 8.0 * x[1] - (x[2] - 6.0).powi(2) + 2.0 * x[3] + 40.0;
    g[5] = -0.5 * (x[0] - 8.0).powi(2) - 2.0 * (x[1] - 4.0).powi(2) - 3.0 * x[4].powi(2) + x[5] + 30.0;
    g[6] = -x[0].powi(2) - 2.0 * (x[1] - 2.0).powi(2) + 2.0 * x[0] * x[1] - 14.0 * x[4] + 6.0 * x[5];
    g[7] = 3.0 * x[0] - 6.0 * x[1] - 12.0 * (x[8] - 8.0).powi(2) + 7.0 * x[9];
}

fn p7_problem<'a>() -> Problem<'a, ()> {
    let min = [-10.0; 10];
    let max = [10.0; 10];
    Problem::new_continuous(&min, &max, 1, 8, 0, |f, g, h, x, _args| {
        p7_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

fn p8_eval(f: &mut [f64], g: &mut [f64], _h: &mut [f64], x: &[f64]) {
    f[0] = x[0] + x[1] + x[2];
    g[0] = 1.0 - 0.0025 * (x[3] + x[5]);
    g[1] = 1.0 - 0.0025 * (x[4] + x[6] - x[3]);
    g[2] = 1.0 - 0.01 * (x[7] - x[4]);
    g[3] = x[0] * x[5] - 833.33252 * x[3] - 100.0 * x[0] + 83333.333;
    g[4] = x[1] * x[6] - 1250.0 * x[4] - x[1] * x[3] + 1250.0 * x[3];
    g[5] = x[2] * x[7] - x[2] * x[4] + 2500.0 * x[4] - 1250000.0;
}

fn p8_problem<'a>() -> Problem<'a, ()> {
    let mut min = [10.0; 8];
    let mut max = [1000.0; 8];
    min[0] = 100.0;
    max[0] = 10000.0;
    min[1] = 1000.0;
    max[1] = 10000.0;
    min[2] = 1000.0;
    max[2] = 10000.0;

    Problem::new_continuous(&min, &max, 1, 6, 0, |f, g, h, x, _args| {
        p8_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

fn p9_eval(f: &mut [f64], _g: &mut [f64], h: &mut [f64], x: &[f64]) {
    f[0] = (x[0] * x[1] * x[2] * x[3] * x[4]).exp();
    h[0] = x[0].powi(2) + x[1].powi(2) + x[2].powi(2) + x[3].powi(2) + x[4].powi(2) - 10.0;
    h[1] = x[1] * x[2] - 5.0 * x[3] * x[4];
    h[2] = x[0].powi(3) + x[1].powi(3) + 1.0;
}

fn p9_problem<'a>() -> Problem<'a, ()> {
    let min = [-2.3, -2.3, -3.2, -3.2, -3.2];
    let max = [2.3, 2.3, 3.2, 3.2, 3.2];
    Problem::new_continuous(&min, &max, 1, 0, 3, |f, g, h, x, _args| {
        p9_eval(f, g, h, x);
        Ok(())
    })
    .unwrap()
}

#[test]
fn test_single_obj_reference_points() {
    let check_point = |eval_fn: &dyn Fn(&mut [f64], &mut [f64], &mut [f64], &[f64]), ng: usize, nh: usize, x_ref: &[f64], f_ref: f64, eps_h: f64| {
        let mut f = vec![0.0; 1];
        let mut g = vec![0.0; ng];
        let mut h = vec![0.0; nh];
        eval_fn(&mut f, &mut g, &mut h, x_ref);
        let f_diff = (f[0] - f_ref).abs();
        let rel_diff = if f_ref.abs() > 1.0 { f_diff / f_ref.abs() } else { f_diff };
        assert!(rel_diff < 1e-3, "f[0] = {}, f_ref = {}", f[0], f_ref);
        for (i, &gi) in g.iter().enumerate() {
            assert!(gi >= -1e-3, "constraint g[{}] = {} violates feasibility", i, gi);
        }
        for (j, &hj) in h.iter().enumerate() {
            let hj_val: f64 = hj;
            assert!(hj_val.abs() <= eps_h + 1e-4, "equality h[{}] = {} exceeds eps_h {}", j, hj_val, eps_h);
        }
    };

    // P1
    check_point(&p1_eval, 2, 0, &[2.246826, 2.381865], 13.59085, 1e-3);

    // P2
    check_point(
        &p2_eval,
        35,
        0,
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 1.0],
        -15.0,
        1e-3,
    );

    // P3
    check_point(&p3_eval, 6, 0, &[78.0, 33.0, 29.995, 45.0, 36.776], -30665.539, 1e-3);

    // P4
    check_point(&p4_eval, 38, 0, &[705.1803, 68.60005, 102.90001, 282.324999, 37.5850413], -1.905155, 1e-3);

    // P5
    check_point(&p5_eval, 5, 0, &[0.2536, 7.141, 7.1044, 0.2536], 2.34021, 1e-3);

    // P6
    check_point(
        &p6_eval,
        4,
        0,
        &[2.330499, 1.951372, -0.4775414, 4.365726, -0.6244870, 1.038131, 1.594227],
        680.63006,
        1e-3,
    );

    // P7
    check_point(
        &p7_eval,
        8,
        0,
        &[
            2.171996, 2.363683, 8.773926, 5.095984, 0.9906548, 1.430574, 1.321644, 9.828726, 8.280092, 8.375927,
        ],
        24.30621,
        1e-3,
    );

    // P8
    check_point(
        &p8_eval,
        6,
        0,
        &[579.3167, 1359.943, 5110.071, 182.0174, 295.5985, 217.9799, 286.4162, 395.5979],
        7049.248,
        1e-3,
    );

    // P9
    check_point(&p9_eval, 0, 3, &[-1.717143, 1.595709, 1.827247, -0.7636413, -0.7636450], 0.05395, 1e-3);
}

#[test]
fn test_single_obj_p1() {
    let prob = p1_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(30).set_t_max(100).set_seed(42);
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);
    let best = solver.best_feasible().unwrap();
    println!("P2 best: {:?}", best.ova());
    assert!(best.is_feasible());
    assert!((best.ova()[0] - 13.59085).abs() < 0.2);
}

#[test]
fn test_single_obj_p2() {
    let prob = p2_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(130).set_n_groups(4).set_t_max(400).set_dt_exc(Some(50)).set_seed(42);
    cfg.set_c_de(0.8).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);
    let best = solver.best_feasible().unwrap();
    assert!(best.is_feasible());
    assert!((best.ova()[0] - (-15.0)).abs() < 1.0);
}

#[test]
fn test_single_obj_p3() {
    let prob = p3_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(50).set_t_max(150).set_seed(42);
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);
    let best = solver.best_feasible().unwrap();
    println!("P2 best: {:?}", best.ova());
    assert!(best.is_feasible());
    assert!((best.ova()[0] - (-30665.539)).abs() < 50.0);
}

#[test]
fn test_single_obj_p4() {
    let prob = p4_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(50).set_t_max(150).set_seed(42);
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);
    let best = solver.best_feasible().unwrap();
    println!("P2 best: {:?}", best.ova());
    assert!(best.is_feasible());
    assert!(best.ova()[0] <= -1.8);
}

#[test]
fn test_single_obj_p5() {
    let prob = p5_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(40).set_t_max(150).set_seed(42);
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);
    let best = solver.best_feasible().unwrap();
    println!("P2 best: {:?}", best.ova());
    assert!(best.is_feasible());
    assert!((best.ova()[0] - 2.34021).abs() < 0.2);
}

#[test]
fn test_single_obj_p6() {
    let prob = p6_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(60).set_n_groups(2).set_t_max(150).set_seed(42);
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);
    let best = solver.best_feasible().unwrap();
    println!("P2 best: {:?}", best.ova());
    assert!(best.is_feasible());
    assert!((best.ova()[0] - 680.63006).abs() < 5.0);
}

#[test]
fn test_single_obj_p7() {
    let prob = p7_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(60).set_n_groups(2).set_t_max(150).set_seed(42);
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);
    let best = solver.best_feasible().unwrap();
    println!("P2 best: {:?}", best.ova());
    assert!(best.is_feasible());
    assert!((best.ova()[0] - 24.30621).abs() < 2.0);
}

#[test]
fn test_single_obj_p8() {
    let prob = p8_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(80).set_n_groups(2).set_t_max(200).set_seed(42);
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);
    let best = solver.best_feasible().unwrap();
    println!("P2 best: {:?}", best.ova());
    assert!(best.is_feasible());
    assert!(best.ova()[0] < 8000.0);
}

#[test]
fn test_single_obj_p9() {
    let prob = p9_problem();
    let mut cfg = Config::new();
    cfg.set_n_sol(50).set_t_max(7000).set_seed(108);
    cfg.set_eps_h(1e-3).unwrap();
    cfg.set_c_de(0.8).unwrap();
    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ();
    let multi = solver.solve_many(5, false, &mut args).unwrap();
    assert!(multi.n_feasible_runs > 0);
    let best = multi.best_of_best.unwrap();
    assert!(best.is_feasible());
    assert!((best.ova()[0] - 0.05395).abs() < 1e-3);
}

#[test]
#[ignore]
fn test_single_obj_paper_suite_ignored() {
    let runs = [
        (p1_problem(), 20, 1, 500, 50, 13.59085),
        (p2_problem(), 130, 4, 500, 50, -15.0),
        (p3_problem(), 50, 1, 500, 50, -30665.539),
        (p4_problem(), 50, 1, 500, 50, -1.905155),
        (p5_problem(), 40, 1, 500, 50, 2.34021),
        (p6_problem(), 70, 2, 500, 50, 680.63006),
        (p7_problem(), 100, 2, 1000, 100, 24.30621),
        (p8_problem(), 80, 2, 5000, 500, 7049.248),
        (p9_problem(), 50, 1, 7000, 500, 0.05395),
    ];

    for (i, (prob, n_sol, n_groups, t_max, dt_exc, f_ref)) in runs.into_iter().enumerate() {
        let mut cfg = Config::new();
        cfg.set_n_sol(n_sol)
            .set_n_groups(n_groups)
            .set_t_max(t_max)
            .set_dt_exc(Some(dt_exc))
            .set_seed(100 + i as u64);
        cfg.set_c_de(0.8).unwrap();

        let mut solver = Solver::new(&cfg, prob).unwrap();
        let mut args = ();
        let multi = solver.solve_many(10, false, &mut args).unwrap();
        assert!(multi.n_feasible_runs > 0, "P{} failed to find feasible solutions in multi-run", i + 1);
        let best_f0 = multi.best_of_best.as_ref().unwrap().ova()[0];
        println!(
            "P{} multi-run: n_feas={}/{} best_f0={:.6} ref={:.6}",
            i + 1,
            multi.n_feasible_runs,
            multi.n_samples,
            best_f0,
            f_ref
        );
    }
}
