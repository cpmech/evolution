use evolution::{Config, CxInt, Initializer, MtInt, Problem, Solver, StrError};
use plotpy::{Curve, Plot};
use russell_lab::{Matrix, Vector, solve_lin_sys};
use std::fs::create_dir_all;
use std::sync::Arc;

/// 10-bar benchmark ground structure (ASOC 2017).
#[derive(Clone, Debug)]
pub struct TrussModel {
    pub coords: Vec<(f64, f64)>,
    pub bars: Vec<(usize, usize)>,
    pub fixed_nodes: Vec<usize>,
    pub loads: Vec<(usize, f64, f64)>,
    pub req_nodes: Vec<usize>,
    pub monitored_node: usize,
    pub e_mod: f64,
    pub rho: f64,
    pub u_awd: f64,
    pub sig_awd: f64,
    pub a_min: f64,
    pub a_max: f64,
}

impl TrussModel {
    pub fn ground10() -> Self {
        let coords = vec![
            (0.0, 0.0),     // Node 0: fixed
            (360.0, 0.0),   // Node 1: Fy = -100
            (720.0, 0.0),   // Node 2: Fy = -100, monitored
            (0.0, 360.0),   // Node 3: fixed
            (360.0, 360.0), // Node 4: free
            (720.0, 360.0), // Node 5: free
        ];

        let bars = vec![
            (0, 1), // 0
            (1, 2), // 1
            (3, 4), // 2
            (1, 4), // 3
            (0, 4), // 4
            (3, 1), // 5
            (4, 5), // 6
            (2, 5), // 7
            (1, 5), // 8
            (4, 2), // 9
        ];

        Self {
            coords,
            bars,
            fixed_nodes: vec![0, 3],
            loads: vec![(1, 0.0, -100.0), (2, 0.0, -100.0)],
            req_nodes: vec![0, 1, 2, 3],
            monitored_node: 2,
            e_mod: 10000.0,
            rho: 0.1,
            u_awd: 5.6,
            sig_awd: 35.0,
            a_min: 0.09,
            a_max: 35.0,
        }
    }
}

/// Workspace for evaluating 10-bar pin-jointed truss FEM model.
#[derive(Clone)]
pub struct TrussWorkspace {
    pub model: Arc<TrussModel>,
}

impl TrussWorkspace {
    pub fn new(model: Arc<TrussModel>) -> Self {
        Self { model }
    }

    pub fn evaluate(&mut self, ova: &mut [f64], oor: &mut [f64], flt: &[f64], int: &[i64]) -> Result<(), StrError> {
        let n_bars = self.model.bars.len();
        let n_total_nodes = self.model.coords.len();

        let mut n_active_bars = 0;
        let mut active_bar_indices = Vec::with_capacity(n_bars);
        for e in 0..n_bars {
            let active = if !int.is_empty() {
                int[e] == 1
            } else {
                flt[e] > self.model.a_min + 1.0e-5
            };
            if active {
                n_active_bars += 1;
                active_bar_indices.push(e);
            }
        }

        let mut node_is_active = vec![false; n_total_nodes];
        for &e in &active_bar_indices {
            let (n1, n2) = self.model.bars[e];
            node_is_active[n1] = true;
            node_is_active[n2] = true;
        }

        let mut active_nodes = Vec::with_capacity(n_total_nodes);
        let mut node_to_active_idx = vec![usize::MAX; n_total_nodes];
        for (n, &is_act) in node_is_active.iter().enumerate() {
            if is_act {
                node_to_active_idx[n] = active_nodes.len();
                active_nodes.push(n);
            }
        }
        let n_active_nodes = active_nodes.len();

        for &req in &self.model.req_nodes {
            if !node_is_active[req] {
                oor[0] = (1 + 2 * n_active_nodes) as f64;
                oor[1] = 1.0;
                oor[2] = 1.0;
                oor[3] = 1.0;
                ova[0] = 0.0;
                ova[1] = 0.0;
                return Ok(());
            }
        }

        let mut d_fixed = 0;
        for &fnod in &self.model.fixed_nodes {
            if node_is_active[fnod] {
                d_fixed += 2;
            }
        }
        let m_mob = 2 * (n_active_nodes as isize) - (n_active_bars as isize) - (d_fixed as isize);
        if m_mob > 0 {
            oor[0] = m_mob as f64;
            oor[1] = 1.0;
            oor[2] = 1.0;
            oor[3] = 1.0;
            ova[0] = 0.0;
            ova[1] = 0.0;
            return Ok(());
        }

        let n_total_dofs = 2 * n_active_nodes;
        let mut is_dof_fixed = vec![false; n_total_dofs];
        for &fnod in &self.model.fixed_nodes {
            if node_is_active[fnod] {
                let act_idx = node_to_active_idx[fnod];
                is_dof_fixed[2 * act_idx] = true;
                is_dof_fixed[2 * act_idx + 1] = true;
            }
        }

        let mut dof_to_free = vec![usize::MAX; n_total_dofs];
        let mut n_free = 0;
        for (d, &fixed) in is_dof_fixed.iter().enumerate() {
            if !fixed {
                dof_to_free[d] = n_free;
                n_free += 1;
            }
        }

        if n_free == 0 {
            oor[0] = 0.0;
            oor[1] = 1.0;
            oor[2] = 1.0;
            oor[3] = 1.0;
            ova[0] = 0.0;
            ova[1] = 0.0;
            return Ok(());
        }

        let mut k_ff = Matrix::new(n_free, n_free);
        let mut rhs = Vector::new(n_free);

        let mut weight = 0.0;
        for &e in &active_bar_indices {
            let (n1, n2) = self.model.bars[e];
            let a_idx1 = node_to_active_idx[n1];
            let a_idx2 = node_to_active_idx[n2];
            let (x1, y1) = self.model.coords[n1];
            let (x2, y2) = self.model.coords[n2];
            let dx = x2 - x1;
            let dy = y2 - y1;
            let l = dx.hypot(dy);
            let area = flt[e];
            weight += self.model.rho * area * l;

            let c = dx / l;
            let s = dy / l;
            let coeff = self.model.e_mod * area / l;

            let elem_dofs = [2 * a_idx1, 2 * a_idx1 + 1, 2 * a_idx2, 2 * a_idx2 + 1];
            let ke = [
                [coeff * c * c, coeff * c * s, -coeff * c * c, -coeff * c * s],
                [coeff * c * s, coeff * s * s, -coeff * c * s, -coeff * s * s],
                [-coeff * c * c, -coeff * c * s, coeff * c * c, coeff * c * s],
                [-coeff * c * s, -coeff * s * s, coeff * c * s, coeff * s * s],
            ];

            for (i, &di) in elem_dofs.iter().enumerate() {
                let fi = dof_to_free[di];
                if fi != usize::MAX {
                    for (j, &dj) in elem_dofs.iter().enumerate() {
                        let fj = dof_to_free[dj];
                        if fj != usize::MAX {
                            k_ff.add(fi, fj, ke[i][j]);
                        }
                    }
                }
            }
        }

        for &(lnod, fx, fy) in &self.model.loads {
            if node_is_active[lnod] {
                let a_idx = node_to_active_idx[lnod];
                let d_x = 2 * a_idx;
                let d_y = 2 * a_idx + 1;
                let f_x = dof_to_free[d_x];
                let f_y = dof_to_free[d_y];
                if f_x != usize::MAX {
                    rhs[f_x] += fx;
                }
                if f_y != usize::MAX {
                    rhs[f_y] += fy;
                }
            }
        }

        if solve_lin_sys(&mut rhs, &mut k_ff).is_err() {
            oor[0] = 0.0;
            oor[1] = 1.0;
            oor[2] = 1.0;
            oor[3] = 1.0;
            ova[0] = 0.0;
            ova[1] = 0.0;
            return Ok(());
        }

        let mut u = vec![0.0; n_total_dofs];
        for d in 0..n_total_dofs {
            let f = dof_to_free[d];
            if f != usize::MAX {
                let val = rhs[f];
                if !val.is_finite() {
                    oor[0] = 0.0;
                    oor[1] = 1.0;
                    oor[2] = 1.0;
                    oor[3] = 1.0;
                    ova[0] = 0.0;
                    ova[1] = 0.0;
                    return Ok(());
                }
                u[d] = val;
            }
        }

        let m_idx = node_to_active_idx[self.model.monitored_node];
        let u_max = u[2 * m_idx + 1].abs();

        let mut max_sig_err: f64 = 0.0;
        for &e in &active_bar_indices {
            let (n1, n2) = self.model.bars[e];
            let a_idx1 = node_to_active_idx[n1];
            let a_idx2 = node_to_active_idx[n2];
            let (x1, y1) = self.model.coords[n1];
            let (x2, y2) = self.model.coords[n2];
            let dx = x2 - x1;
            let dy = y2 - y1;
            let l = dx.hypot(dy);
            let c = dx / l;
            let s = dy / l;

            let u1x = u[2 * a_idx1];
            let u1y = u[2 * a_idx1 + 1];
            let u2x = u[2 * a_idx2];
            let u2y = u[2 * a_idx2 + 1];

            let sig = (self.model.e_mod / l) * (c * (u2x - u1x) + s * (u2y - u1y));
            let err_s = sig.abs() - self.model.sig_awd;
            if err_s > max_sig_err {
                max_sig_err = err_s;
            }
        }

        let err_u = (u_max - self.model.u_awd).max(0.0);
        let err_s = max_sig_err.max(0.0);

        ova[0] = weight;
        ova[1] = u_max;
        oor[0] = 0.0;
        oor[1] = 0.0;
        oor[2] = err_u;
        oor[3] = err_s;

        Ok(())
    }
}

fn parse_reference_dat(content: &str) -> (Vec<f64>, Vec<f64>) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('w') {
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
    let model = Arc::new(TrussModel::ground10());
    let ws = TrussWorkspace::new(Arc::clone(&model));

    let flt_min = vec![model.a_min; 10];
    let flt_max = vec![model.a_max; 10];
    let int_min = vec![0; 10];
    let int_max = vec![1; 10];

    let prob = Problem::new_oor(
        &flt_min,
        &flt_max,
        &int_min,
        &int_max,
        2,
        4,
        |ova, oor, flt, int, ws_arg: &mut TrussWorkspace| ws_arg.evaluate(ova, oor, flt, int),
    )?;

    let mut cfg = Config::new();
    cfg.set_n_sol(200)
        .set_n_groups(4)
        .set_t_max(200)
        .set_bin_int(true)
        .set_cx_int(CxInt::MultiPoint { n_cuts: 1 })
        .set_mt_int(MtInt::Binary)
        .set_initializer(Initializer::Uniform)
        .set_c_de(0.8)?
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob)?;
    let mut args = ws;
    let stats = solver.solve(&mut args, None)?;
    println!(
        "Evolution solved: {} feasible individuals found in {} generations",
        stats.n_feasible,
        cfg.t_max()
    );

    let pf = solver.pareto_front();
    let mut front_w: Vec<f64> = pf.iter().map(|s| s.ova()[0]).collect();
    let mut front_u: Vec<f64> = pf.iter().map(|s| s.ova()[1]).collect();

    // Sort ascending by weight for clean plotting
    let mut indices: Vec<usize> = (0..front_w.len()).collect();
    indices.sort_by(|&i, &j| front_w[i].partial_cmp(&front_w[j]).unwrap_or(std::cmp::Ordering::Equal));
    front_w = indices.iter().map(|&i| front_w[i]).collect();
    front_u = indices.iter().map(|&i| front_u[i]).collect();

    let (ref_w, ref_u) = parse_reference_dat(include_str!("../data/p460_fig300.dat"));

    let mut curve_ref = Curve::new();
    curve_ref
        .set_label("Reference (Deb 2001)")
        .set_line_color("black")
        .set_line_style("-")
        .set_line_width(1.5);
    curve_ref.draw(&ref_w, &ref_u);

    let mut curve_front = Curve::new();
    curve_front
        .set_label("evolution Rank-0")
        .set_line_style("None")
        .set_marker_style("o")
        .set_marker_color("red")
        .set_marker_line_color("black")
        .set_marker_size(5.0);
    curve_front.draw(&front_w, &front_u);

    let mut plot = Plot::new();
    plot.add(&curve_ref);
    plot.add(&curve_front);
    plot.set_title("10-Bar Truss Topology Optimization");
    plot.grid_labels_legend("Weight [lb]", "Deflection [in]");

    let out_dir = std::env::temp_dir().join("evolution");
    create_dir_all(&out_dir).map_err(|_| "failed to create output directory")?;
    let out_path = out_dir.join("truss_pareto.svg");
    plot.save(&out_path)?;
    println!("Saved truss Pareto front plot to {:?}", out_path);

    Ok(())
}
