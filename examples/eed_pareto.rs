use evolution::{Config, Problem, Solver, StrError};
use plotpy::{Curve, Plot};
use std::fs::create_dir_all;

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

    pub fn fuel_cost(&self, p: &[f64]) -> f64 {
        let mut cost = 0.0;
        for i in 0..6 {
            cost += Self::A[i] + Self::B[i] * p[i] + Self::C[i] * p[i] * p[i];
        }
        cost
    }

    pub fn emission(&self, p: &[f64]) -> f64 {
        let mut em = 0.0;
        for i in 0..6 {
            em += Self::ALPHA[i] + Self::BETA[i] * p[i] + Self::GAMMA[i] * p[i] * p[i] + Self::ZETA[i] * (Self::LAMBDA[i] * p[i]).exp();
        }
        em
    }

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

    pub fn balance(&self, p: &[f64]) -> f64 {
        let sum_p: f64 = p.iter().sum();
        sum_p - self.p_demand - self.p_loss(p)
    }
}

fn parse_reference_dat(content: &str) -> (Vec<f64>, Vec<f64>) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("cost") {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() >= 2 {
            if let (Ok(x), Ok(y)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    (xs, ys)
}

fn main() -> Result<(), StrError> {
    let sys = EedSystem::new(false); // lossy bi-objective

    let prob = Problem::new_continuous(
        &EedSystem::P_MIN,
        &EedSystem::P_MAX,
        2, // cost, emission
        0,
        1, // equality balance
        move |f, _g, h, x, _args: &mut ()| {
            f[0] = sys.fuel_cost(x);
            f[1] = sys.emission(x);
            h[0] = sys.balance(x);
            Ok(())
        },
    )?;

    let mut cfg = Config::new();
    cfg.set_n_sol(200)
        .set_n_groups(4)
        .set_t_max(400)
        .set_eps_h(1.0e-3)?
        .set_c_de(0.8)?
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob)?;
    let mut args: () = ();
    let stats = solver.solve(&mut args, None)?;
    println!(
        "Evolution solved: {} feasible individuals found in {} generations",
        stats.n_feasible,
        cfg.t_max()
    );

    let pf = solver.pareto_front();
    let mut front_cost: Vec<f64> = pf.iter().map(|s| s.ova()[0]).collect();
    let mut front_em: Vec<f64> = pf.iter().map(|s| s.ova()[1]).collect();

    // Sort ascending by cost for plotting
    let mut indices: Vec<usize> = (0..front_cost.len()).collect();
    indices.sort_by(|&i, &j| front_cost[i].partial_cmp(&front_cost[j]).unwrap_or(std::cmp::Ordering::Equal));
    front_cost = indices.iter().map(|&i| front_cost[i]).collect();
    front_em = indices.iter().map(|&i| front_em[i]).collect();

    let (ref_cost, ref_em) = parse_reference_dat(include_str!("../data/abido2006-fig8.dat"));

    let mut curve_ref = Curve::new();
    curve_ref
        .set_label("Reference (Abido 2006)")
        .set_line_color("black")
        .set_line_style("-")
        .set_line_width(1.5);
    curve_ref.draw(&ref_cost, &ref_em);

    let mut curve_front = Curve::new();
    curve_front
        .set_label("evolution Rank-0")
        .set_line_style("None")
        .set_marker_style("o")
        .set_marker_color("#0066cc")
        .set_marker_line_color("black")
        .set_marker_size(5.0);
    curve_front.draw(&front_cost, &front_em);

    let mut plot = Plot::new();
    plot.add(&curve_ref);
    plot.add(&curve_front);
    plot.set_title("IEEE 30-Bus Lossy EED Pareto Front");
    plot.grid_labels_legend("Fuel Cost [$/h]", "Emission [ton/h]");

    let out_dir = std::env::temp_dir().join("evolution");
    create_dir_all(&out_dir).map_err(|_| "failed to create output directory")?;
    let out_path = out_dir.join("eed_pareto.svg");
    plot.save(&out_path)?;
    println!("Saved EED Pareto front plot to {:?}", out_path);

    Ok(())
}
