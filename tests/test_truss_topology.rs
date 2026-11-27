#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use evolution::{Config, CxInt, Initializer, MtInt, Problem, Solver, StrError};
use russell_lab::{Matrix, Vector, solve_lin_sys};
use std::sync::Arc;

/// 2D pin-jointed elastic truss ground structure model.
#[derive(Clone, Debug)]
pub struct TrussModel {
    pub coords: Vec<(f64, f64)>,
    pub bars: Vec<(usize, usize)>,
    pub fixed_nodes: Vec<usize>,
    pub loads: Vec<(usize, f64, f64)>,
    pub req_nodes: Vec<usize>,
    pub monitored_node: Option<usize>,
    pub e_mod: f64,
    pub rho: f64,
    pub u_awd: f64,
    pub sig_awd: f64,
    pub a_min: f64,
    pub a_max: f64,
}

impl TrussModel {
    /// 10-bar benchmark ground structure (ASOC 2017).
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
            monitored_node: Some(2),
            e_mod: 10000.0,
            rho: 0.1,
            u_awd: 5.6,
            sig_awd: 35.0,
            a_min: 0.09,
            a_max: 35.0,
        }
    }

    /// 15-node, 36-bar cantilever truss ground structure.
    pub fn cantilever() -> Self {
        let coords = vec![
            (0.0, 0.0),     // 0: fixed
            (180.0, 0.0),   // 1: loaded Fy = -100
            (360.0, 0.0),   // 2: loaded Fy = -100, req
            (540.0, 0.0),   // 3: loaded Fy = -100
            (720.0, 0.0),   // 4: loaded Fy = -100, req
            (0.0, 180.0),   // 5: fixed
            (180.0, 180.0), // 6
            (360.0, 180.0), // 7
            (540.0, 180.0), // 8
            (720.0, 180.0), // 9
            (0.0, 360.0),   // 10: fixed, req
            (180.0, 360.0), // 11
            (360.0, 360.0), // 12
            (540.0, 360.0), // 13
            (720.0, 360.0), // 14
        ];

        let bars = vec![
            (0, 1),   // 0
            (1, 2),   // 1
            (2, 3),   // 2
            (3, 4),   // 3
            (5, 6),   // 4
            (1, 6),   // 5
            (0, 6),   // 6
            (5, 1),   // 7
            (6, 7),   // 8
            (2, 7),   // 9
            (1, 7),   // 10
            (6, 2),   // 11
            (7, 8),   // 12
            (3, 8),   // 13
            (2, 8),   // 14
            (7, 3),   // 15
            (8, 9),   // 16
            (4, 9),   // 17
            (3, 9),   // 18
            (8, 4),   // 19
            (10, 11), // 20
            (6, 11),  // 21
            (5, 11),  // 22
            (10, 6),  // 23
            (11, 12), // 24
            (7, 12),  // 25
            (6, 12),  // 26
            (11, 7),  // 27
            (12, 13), // 28
            (8, 13),  // 29
            (7, 13),  // 30
            (12, 8),  // 31
            (13, 14), // 32
            (9, 14),  // 33
            (8, 14),  // 34
            (13, 9),  // 35
        ];

        Self {
            coords,
            bars,
            fixed_nodes: vec![0, 5, 10],
            loads: vec![(1, 0.0, -100.0), (2, 0.0, -100.0), (3, 0.0, -100.0), (4, 0.0, -100.0)],
            req_nodes: vec![0, 10, 2, 4],
            monitored_node: None,
            e_mod: 10000.0,
            rho: 0.1,
            u_awd: 5.6,
            sig_awd: 35.0,
            a_min: 0.09,
            a_max: 35.0,
        }
    }
}

/// Workspace for evaluating 2D pin-jointed truss FEM models.
#[derive(Clone)]
pub struct TrussWorkspace {
    pub model: Arc<TrussModel>,
}

impl TrussWorkspace {
    pub fn new(model: Arc<TrussModel>) -> Self {
        Self { model }
    }

    /// Evaluates finite element model and computes objective values (OVAs) and out-of-range penalties (OORs).
    pub fn evaluate(&mut self, ova: &mut [f64], oor: &mut [f64], flt: &[f64], int: &[i64]) -> Result<(), StrError> {
        let n_bars = self.model.bars.len();
        let n_total_nodes = self.model.coords.len();

        // 1. Determine active bars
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

        // 2. Determine active nodes (incident to >= 1 active bar)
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

        // 3. Check required nodes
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

        // 4. Count active restrained DOFs d_fixed and Maxwell mobility
        let mut d_fixed = 0;
        for &fnod in &self.model.fixed_nodes {
            if node_is_active[fnod] {
                d_fixed += 2; // ux and uy restrained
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

        // 5. Setup DOFs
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

        // 6. Assemble reduced stiffness matrix K_ff and load vector rhs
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
                let f_y = dof_dof_free_safe(&dof_to_free, d_y);
                if f_x != usize::MAX {
                    rhs[f_x] += fx;
                }
                if f_y != usize::MAX {
                    rhs[f_y] += fy;
                }
            }
        }

        // 7. Solve
        if solve_lin_sys(&mut rhs, &mut k_ff).is_err() {
            oor[0] = 0.0;
            oor[1] = 1.0;
            oor[2] = 1.0;
            oor[3] = 1.0;
            ova[0] = 0.0;
            ova[1] = 0.0;
            return Ok(());
        }

        // Reconstruct displacement vector u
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

        // 8. Find maximum monitored deflection
        let u_max = match self.model.monitored_node {
            Some(m_node) => {
                let act_idx = node_to_active_idx[m_node];
                u[2 * act_idx + 1].abs()
            }
            None => {
                let mut max_uy: f64 = 0.0;
                for act_idx in 0..n_active_nodes {
                    let uy = u[2 * act_idx + 1].abs();
                    if uy > max_uy {
                        max_uy = uy;
                    }
                }
                max_uy
            }
        };

        // 9. Find maximum stress error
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

fn dof_dof_free_safe(dof_to_free: &[usize], d: usize) -> usize {
    if d < dof_to_free.len() { dof_to_free[d] } else { usize::MAX }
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
fn test_truss_fem_oracle_ground10() {
    let model = Arc::new(TrussModel::ground10());
    let mut ws = TrussWorkspace::new(model);
    let mut ova = [0.0; 2];
    let mut oor = [0.0; 4];

    // Reference Point A from ground10.tex
    let a_a = [
        7.199095, 5.218173, 10.811224, 0.090000, 6.536961, 4.168413, 35.0, 32.914802, 9.640983, 10.514602,
    ];
    // In ground10.tex Point A has bars 0, 1, 2, 4, 5, 9 active:
    let ena_a = [1, 1, 1, 0, 1, 1, 0, 0, 0, 1];
    ws.evaluate(&mut ova, &mut oor, &a_a, &ena_a).unwrap();
    assert_eq!(oor, [0.0, 0.0, 0.0, 0.0]);
    assert!((ova[0] - 1916.57).abs() < 0.05, "Weight was {}", ova[0]);
    assert!((ova[1] - 5.548027).abs() < 1.0e-4, "Deflection was {}", ova[1]);

    // Also verify behavior when enabled = [1; 10]
    let ena_all = [1; 10];
    ws.evaluate(&mut ova, &mut oor, &a_a, &ena_all).unwrap();
    assert_eq!(oor[0], 0.0);
    assert_eq!(oor[1], 0.0);

    // Reference Point B from ground10.tex
    let a_b = [
        12.216014, 7.722140, 14.233473, 2.305935, 13.535455, 5.771311, 0.090000, 0.090000, 0.090000, 12.582181,
    ];
    // Case with 0.09 on bars 6,7,8 (ground10.tex):
    let ena_b_tex = [1, 1, 1, 0, 1, 1, 1, 1, 1, 1];
    ws.evaluate(&mut ova, &mut oor, &a_b, &ena_b_tex).unwrap();
    assert_eq!(oor, [0.0, 0.0, 0.0, 0.0]);
    assert!((ova[0] - 2864.76).abs() < 0.05, "Weight was {}", ova[0]);
    assert!((ova[1] - 3.626781).abs() < 1.0e-4, "Deflection was {}", ova[1]);

    // Case with BinInt active where bars 6,7,8 are disabled:
    let ena_b_bin = [1, 1, 1, 1, 1, 1, 0, 0, 0, 1];
    ws.evaluate(&mut ova, &mut oor, &a_b, &ena_b_bin).unwrap();
    assert_eq!(oor, [0.0, 0.0, 0.0, 0.0]);
    assert!((ova[0] - 2936.71).abs() < 0.05, "Weight was {}", ova[0]);
    assert!((ova[1] - 3.857018).abs() < 1.0e-4, "Deflection was {}", ova[1]);

    // Reference Point E from ground10.tex
    let a_e = [35.0, 35.0, 35.0, 0.09, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0];
    let ena_e = [1, 1, 1, 0, 1, 1, 1, 1, 1, 1];
    ws.evaluate(&mut ova, &mut oor, &a_e, &ena_e).unwrap();
    assert_eq!(oor, [0.0, 0.0, 0.0, 0.0]);
    assert!((ova[0] - 13427.64).abs() < 0.05, "Weight was {}", ova[0]);
    assert!((ova[1] - 1.117026).abs() < 1.0e-4, "Deflection was {}", ova[1]);
}

#[test]
fn test_ground10_topology_optimization() {
    let ref_p460 = parse_dat_file(include_str!("../data/p460_fig300.dat"));
    assert!(!ref_p460.is_empty());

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
        2, // weight, deflection
        4, // mobility, failed, errU, errS
        |ova, oor, flt, int, ws_arg: &mut TrussWorkspace| ws_arg.evaluate(ova, oor, flt, int),
    )
    .unwrap();

    let mut cfg = Config::new();
    cfg.set_n_sol(100)
        .set_n_groups(2)
        .set_t_max(120)
        .set_bin_int(true)
        .set_cx_int(CxInt::MultiPoint { n_cuts: 1 })
        .set_mt_int(MtInt::Binary)
        .set_initializer(Initializer::Uniform)
        .set_c_de(0.8)
        .unwrap()
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ws;
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);

    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Pareto front must not be empty");

    for ind in &pf {
        assert_eq!(ind.oor(), &[0.0, 0.0, 0.0, 0.0]);
        assert!(ind.ova()[1] <= 5.6001, "u_max <= 5.6 violated: {}", ind.ova()[1]);
    }

    let min_weight = pf.iter().map(|s| s.ova()[0]).fold(f64::INFINITY, f64::min);
    let min_deflection = pf.iter().map(|s| s.ova()[1]).fold(f64::INFINITY, f64::min);

    assert!(min_weight < 2600.0, "Expected low-weight design < 2600, got {}", min_weight);
    assert!(min_deflection < 2.0, "Expected low-deflection design < 2.0, got {}", min_deflection);
}

#[test]
fn test_cantilever_36bar_topology() {
    let model = Arc::new(TrussModel::cantilever());
    let ws = TrussWorkspace::new(Arc::clone(&model));

    let flt_min = vec![model.a_min; 36];
    let flt_max = vec![model.a_max; 36];
    let int_min = vec![0; 36];
    let int_max = vec![1; 36];

    let prob = Problem::new_oor(
        &flt_min,
        &flt_max,
        &int_min,
        &int_max,
        2, // weight, deflection
        4, // mobility, failed, errU, errS
        |ova, oor, flt, int, ws_arg: &mut TrussWorkspace| ws_arg.evaluate(ova, oor, flt, int),
    )
    .unwrap();

    let mut cfg = Config::new();
    cfg.set_n_sol(80)
        .set_n_groups(2)
        .set_t_max(60)
        .set_bin_int(true)
        .set_cx_int(CxInt::MultiPoint { n_cuts: 1 })
        .set_mt_int(MtInt::Binary)
        .set_initializer(Initializer::Uniform)
        .set_c_de(0.8)
        .unwrap()
        .set_seed(1234);

    let mut solver = Solver::new(&cfg, prob).unwrap();
    let mut args = ws;
    let stats = solver.solve(&mut args, None).unwrap();
    assert!(stats.n_feasible > 0);

    let pf = solver.pareto_front();
    assert!(!pf.is_empty(), "Discovered feasible Rank-0 cantilever designs");
    for ind in &pf {
        assert_eq!(ind.oor(), &[0.0, 0.0, 0.0, 0.0]);
    }
}
