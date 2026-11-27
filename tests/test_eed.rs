#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use evolution::{Config, Problem, Solver};

/// 6-generator EED system model parameters.
#[derive(Clone, Copy, Debug)]
pub struct EedSystem {
    pub p_demand: f64,
    pub lossless: bool,
}

impl EedSystem {
    pub const A: [f64; 6] = [10.0, 10.0, 20.0, 10.0, 20.0, 10.0];
    pub const B: [f64; 6] = [200.0, 150.0, 180.0, 100.0, 180.0, 150.0];
    pub const C: [f64; 6] = [100.0, 120.0, 40.0, 60.0, 40.0, 100.0];

    pub const ALPHA: [f64; 6] = [0.04091, 0.02543, 0.04258, 0.05326, 0.04258, 0.06131];
    pub const BETA: [f64; 6] = [-0.05554, -0.06047, -0.05094, -0.03550, -0.05094, -0.05555];
    pub const GAMMA: [f64; 6] = [0.06490, 0.05638, 0.04586, 0.03380, 0.04586, 0.05151];
    pub const ZETA: [f64; 6] = [2.0e-4, 5.0e-4, 1.0e-6, 2.0e-3, 1.0e-6, 1.0e-5];
    pub const LAMBDA: [f64; 6] = [2.857, 3.333, 8.000, 2.000, 8.000, 6.667];

    pub const P_MIN: [f64; 6] = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05];
    pub const P_MAX: [f64; 6] = [0.50, 0.60, 1.00, 1.20, 1.00, 0.60];

    pub const B00: f64 = 0.00098573;
    pub const B0: [f64; 6] = [-0.0107, 0.0060, -0.0017, 0.0009, 0.0002, 0.0030];
    pub const B_MAT: [[f64; 6]; 6] = [
        [0.1382, -0.0299, 0.0044, -0.0022, -0.0010, -0.0008],
        [-0.0299, 0.0487, -0.0025, 0.0004, 0.0016, 0.0041],
        [0.0044, -0.0025, 0.0182, -0.0070, -0.0066, -0.0066],
        [-0.0022, 0.0004, -0.0070, 0.0137, 0.0050, 0.0033],
        [-0.0010, 0.0016, -0.0066, 0.0050, 0.0109, 0.0005],
        [-0.0008, 0.0041, -0.0066, 0.0033, 0.0005, 0.0244],
    ];

    pub fn new(lossless: bool) -> Self {
        Self { p_demand: 2.834, lossless }
    }

    /// Evaluates fuel cost ($/h).
    pub fn fuel_cost(&self, p: &[f64]) -> f64 {
        let mut cost = 0.0;
        for i in 0..6 {
            cost += Self::A[i] + Self::B[i] * p[i] + Self::C[i] * p[i] * p[i];
        }
        cost
    }

    /// Evaluates pollutant emission (ton/h).
    pub fn emission(&self, p: &[f64]) -> f64 {
        let mut em = 0.0;
        for i in 0..6 {
            em += Self::ALPHA[i] + Self::BETA[i] * p[i] + Self::GAMMA[i] * p[i] * p[i] + Self::ZETA[i] * (Self::LAMBDA[i] * p[i]).exp();
        }
        em
    }

    /// Evaluates transmission power loss P_loss.
    pub fn p_loss(&self, p: &[f64]) -> f64 {
        if self.lossless {
            return 0.0;
        }
        let mut loss = Self::B00;
        for i in 0..6 {
            loss += Self::B0[i] * p[i];
            for j in 0..6 {
                loss += p[i] * Self::B_MAT[i][j] * p[j];
            }
        }
        loss
    }

    /// Evaluates load balance constraint h_0 = sum(P_i) - P_demand - P_loss.
    pub fn balance(&self, p: &[f64]) -> f64 {
        let sum_p: f64 = p.iter().sum();
        sum_p - self.p_demand - self.p_loss(p)
    }
}

/// Helper function to parse reference tables with whitespace-separated values.
fn parse_dat_file(content: &str) -> Vec<(f64, f64)> {
    let mut points = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("cost") || trimmed.starts_with("w") {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() >= 2 {
            if let (Ok(x), Ok(y)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                points.push((x, y));
            }
        }
    }
    points
}

#[test]
fn test_eed_reference_points() {
    let lossless = EedSystem::new(true);
    let lossy = EedSystem::new(false);

    // Published points from eed3.tex (lossless case)
    let p3_a = [0.105173, 0.301731, 0.519581, 1.012547, 0.536716, 0.357262];
    let cost3_a = lossless.fuel_cost(&p3_a);
    let em3_a = lossless.emission(&p3_a);
    let bal3_a = lossless.balance(&p3_a).abs();
    assert!((cost3_a - 599.9026).abs() < 1.0e-2);
    assert!((em3_a - 0.222090).abs() < 1.0e-5);
    assert!(bal3_a <= 1.0e-3);

    let p3_f = [0.406427, 0.457721, 0.540046, 0.382793, 0.536646, 0.510990];
    let cost3_f = lossless.fuel_cost(&p3_f);
    let em3_f = lossless.emission(&p3_f);
    let bal3_f = lossless.balance(&p3_f).abs();
    assert!((cost3_f - 638.4239).abs() < 1.0e-2);
    assert!((em3_f - 0.194203).abs() < 1.0e-5);
    assert!(bal3_f <= 1.0e-3);

    // Published points from eed4.tex (lossy case)
    let p4_a = [0.126417, 0.292892, 0.580853, 0.988574, 0.529353, 0.340504];
    let cost4_a = lossy.fuel_cost(&p4_a);
    let em4_a = lossy.emission(&p4_a);
    let bal4_a = lossy.balance(&p4_a).abs();
    assert!((cost4_a - 605.8149).abs() < 1.0e-2);
    assert!((em4_a - 0.220304).abs() < 1.0e-5);
    assert!(bal4_a <= 1.0e-3);

    let p4_f = [0.412990, 0.466577, 0.540581, 0.387875, 0.544981, 0.515906];
    let cost4_f = lossy.fuel_cost(&p4_f);
    let em4_f = lossy.emission(&p4_f);
    let bal4_f = lossy.balance(&p4_f).abs();
    assert!((cost4_f - 646.5502).abs() < 1.0e-2);
    assert!((em4_f - 0.194181).abs() < 1.0e-5);
    assert!(bal4_f <= 1.0e-3);
}

#[test]
fn test_eed_single_obj_cost_and_emission() {
    let sys = EedSystem::new(true);

    // Case 1: min Cost, lossless, eps_h = 1e-3
    let prob_cost = Problem::new_continuous(&EedSystem::P_MIN, &EedSystem::P_MAX, 1, 0, 1, move |f, _g, h, x, _args: &mut ()| {
        f[0] = sys.fuel_cost(x);
        h[0] = sys.balance(x);
        Ok(())
    })
    .unwrap();

    let mut cfg1 = Config::new();
    cfg1.set_n_sol(100)
        .set_n_groups(2)
        .set_t_max(250)
        .set_eps_h(1.0e-3)
        .unwrap()
        .set_c_de(0.8)
        .unwrap()
        .set_seed(42);

    let mut solver1 = Solver::new(&cfg1, prob_cost).unwrap();
    let mut args: () = ();
    let stats1 = solver1.solve(&mut args, None).unwrap();
    assert!(stats1.n_feasible > 0);

    let best_cost = solver1.best_feasible().unwrap();
    let h0_cost = sys.balance(best_cost.flt()).abs();
    assert!(best_cost.ova()[0] <= 601.5, "Cost was {}", best_cost.ova()[0]);
    assert!(h0_cost <= 1.0e-3, "h0 violation was {}", h0_cost);

    // Case 2: min Emission, lossless, eps_h = 1e-3
    let prob_em = Problem::new_continuous(&EedSystem::P_MIN, &EedSystem::P_MAX, 1, 0, 1, move |f, _g, h, x, _args: &mut ()| {
        f[0] = sys.emission(x);
        h[0] = sys.balance(x);
        Ok(())
    })
    .unwrap();

    let mut cfg2 = Config::new();
    cfg2.set_n_sol(100)
        .set_n_groups(2)
        .set_t_max(250)
        .set_eps_h(1.0e-3)
        .unwrap()
        .set_c_de(0.8)
        .unwrap()
        .set_seed(1234);

    let mut solver2 = Solver::new(&cfg2, prob_em).unwrap();
    let stats2 = solver2.solve(&mut args, None).unwrap();
    assert!(stats2.n_feasible > 0);

    let best_em = solver2.best_feasible().unwrap();
    let h0_em = sys.balance(best_em.flt()).abs();
    assert!(best_em.ova()[0] <= 0.195, "Emission was {}", best_em.ova()[0]);
    assert!(h0_em <= 1.0e-3, "h0 violation was {}", h0_em);
}

#[test]
fn test_eed_biobjective_lossless_and_lossy() {
    let ref_fig6 = parse_dat_file(include_str!("../data/abido2006-fig6.dat"));
    let ref_fig8 = parse_dat_file(include_str!("../data/abido2006-fig8.dat"));
    assert!(!ref_fig6.is_empty());
    assert!(!ref_fig8.is_empty());

    let mut args: () = ();

    // Case 3: lossless bi-objective
    let sys_lossless = EedSystem::new(true);
    let prob3 = Problem::new_continuous(&EedSystem::P_MIN, &EedSystem::P_MAX, 2, 0, 1, move |f, _g, h, x, _args: &mut ()| {
        f[0] = sys_lossless.fuel_cost(x);
        f[1] = sys_lossless.emission(x);
        h[0] = sys_lossless.balance(x);
        Ok(())
    })
    .unwrap();

    let mut cfg3 = Config::new();
    cfg3.set_n_sol(150)
        .set_n_groups(2)
        .set_t_max(300)
        .set_eps_h(1.0e-3)
        .unwrap()
        .set_c_de(0.8)
        .unwrap()
        .set_seed(777);

    let mut solver3 = Solver::new(&cfg3, prob3).unwrap();
    let stats3 = solver3.solve(&mut args, None).unwrap();
    assert!(stats3.n_feasible > 0);

    let pf3 = solver3.pareto_front();
    assert!(!pf3.is_empty());
    for ind in &pf3 {
        let h0 = sys_lossless.balance(ind.flt()).abs();
        assert!(h0 <= 1.0e-3, "Lossless pf solution has h0 = {}", h0);
    }

    let min_cost3 = pf3.iter().map(|s| s.ova()[0]).fold(f64::INFINITY, f64::min);
    let min_em3 = pf3.iter().map(|s| s.ova()[1]).fold(f64::INFINITY, f64::min);
    assert!(min_cost3 <= 605.0, "Lossless min cost: {}", min_cost3);
    assert!(min_em3 <= 0.196, "Lossless min emission: {}", min_em3);

    // Case 4: lossy bi-objective
    let sys_lossy = EedSystem::new(false);
    let prob4 = Problem::new_continuous(&EedSystem::P_MIN, &EedSystem::P_MAX, 2, 0, 1, move |f, _g, h, x, _args: &mut ()| {
        f[0] = sys_lossy.fuel_cost(x);
        f[1] = sys_lossy.emission(x);
        h[0] = sys_lossy.balance(x);
        Ok(())
    })
    .unwrap();

    let mut cfg4 = Config::new();
    cfg4.set_n_sol(150)
        .set_n_groups(2)
        .set_t_max(300)
        .set_eps_h(1.0e-3)
        .unwrap()
        .set_c_de(0.8)
        .unwrap()
        .set_seed(888);

    let mut solver4 = Solver::new(&cfg4, prob4).unwrap();
    let stats4 = solver4.solve(&mut args, None).unwrap();
    assert!(stats4.n_feasible > 0);

    let pf4 = solver4.pareto_front();
    assert!(!pf4.is_empty());
    for ind in &pf4 {
        let h0 = sys_lossy.balance(ind.flt()).abs();
        assert!(h0 <= 1.0e-3, "Lossy pf solution has h0 = {}", h0);
    }

    let min_cost4 = pf4.iter().map(|s| s.ova()[0]).fold(f64::INFINITY, f64::min);
    let min_em4 = pf4.iter().map(|s| s.ova()[1]).fold(f64::INFINITY, f64::min);
    assert!(min_cost4 <= 612.0, "Lossy min cost: {}", min_cost4);
    assert!(min_em4 <= 0.196, "Lossy min emission: {}", min_em4);
}
