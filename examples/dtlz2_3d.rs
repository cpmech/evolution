use evolution::{Config, NoArgs, Problem, Solver, StrError, calc_pareto_surface_error};
use plotpy::{Curve, Plot, Surface};
use std::f64::consts::PI;

fn main() -> Result<(), StrError> {
    // Define 3-objective DTLZ2 problem
    let flt_min = vec![0.0; 12];
    let flt_max = vec![1.0; 12];
    let prob = Problem::new_continuous(&flt_min, &flt_max, 3, 0, 0, |f, _g, _h, x, _args: &mut NoArgs| {
        let mut c = 0.0;
        for i in 2..12 {
            c += (x[i] - 0.5).powi(2);
        }
        f[0] = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).cos();
        f[1] = (1.0 + c) * (x[0] * PI / 2.0).cos() * (x[1] * PI / 2.0).sin();
        f[2] = (1.0 + c) * (x[0] * PI / 2.0).sin();
        Ok(())
    })?;

    // Configure solver for 3-objective optimization
    let mut cfg = Config::new();
    cfg.set_n_sol(200)
        .set_n_groups(5)
        .set_t_max(300)
        .set_dt_exc(Some(50))
        .set_c_de(0.01)?
        .set_seed(42);

    let mut solver = Solver::new(&cfg, prob)?;
    let mut args: NoArgs = 0;
    let stats = solver.solve(&mut args, None)?;

    let err =
        calc_pareto_surface_error(solver.solutions(), |f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0).ok_or("no feasible rank-0 solutions")?;

    println!("{}", stats);
    println!("Surface RMS error E: {:.6e}", err);

    // Plot unit octant sphere mesh and Rank-0 points
    let mut surface = Surface::new();
    surface
        .set_with_surface(true)
        .set_with_wireframe(true)
        .set_surf_color("#a0c4ff")
        .set_wire_line_color("#1862ab")
        .set_wire_line_width(0.5);
    surface.draw_hemisphere(&[0.0, 0.0, 0.0], 1.0, 0.0, 90.0, 21, 21, false)?;

    let mut curve = Curve::new();
    curve
        .set_line_style("None")
        .set_marker_style("o")
        .set_marker_size(5.0)
        .set_marker_color("#e86f16")
        .set_marker_line_color("#b34700")
        .set_marker_line_width(0.5);

    let pf = solver.pareto_front();
    let mut x = Vec::with_capacity(pf.len());
    let mut y = Vec::with_capacity(pf.len());
    let mut z = Vec::with_capacity(pf.len());
    for sol in pf {
        x.push(sol.ova()[0]);
        y.push(sol.ova()[1]);
        z.push(sol.ova()[2]);
    }
    curve.draw_3d(&x, &y, &z);

    let mut plot = Plot::new();
    plot.add(&surface);
    plot.add(&curve);
    plot.set_camera(30.0, 45.0);

    let out_dir = std::env::temp_dir().join("evolution");
    std::fs::create_dir_all(&out_dir).map_err(|_| "failed to create output directory")?;
    let filepath = out_dir.join("dtlz2_3d.svg");
    plot.save(&filepath)?;
    println!("Plot saved to {:?}", filepath);

    Ok(())
}
