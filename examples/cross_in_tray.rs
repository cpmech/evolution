use evolution::{Config, Problem, Solver, StrError};
use plotpy::{Contour, Curve, Plot, generate3d};
use std::f64::consts::PI;

const SAVE_FIGURE: bool = true;

fn cross_in_tray_f(x0: f64, x1: f64) -> f64 {
    let r = (x0 * x0 + x1 * x1).sqrt();
    let exp_term = (100.0 - r / PI).abs().exp();
    let term = (x0.sin() * x1.sin() * exp_term).abs() + 1.0;
    -0.0001 * term.powf(0.1)
}

fn main() -> Result<(), StrError> {
    let prob = Problem::new_continuous(&[-10.0, -10.0], &[10.0, 10.0], 1, 0, 0, |f, _g, _h, x, _args| {
        f[0] = cross_in_tray_f(x[0], x[1]);
        Ok(())
    })?;

    let mut cfg = Config::new();
    cfg.set_n_sol(80).set_t_max(500).set_seed(42);

    let mut solver = Solver::new(&cfg, prob)?;
    let mut args = ();
    let stats = solver.solve(&mut args, None)?;

    println!("{}", stats);
    if let Some(best) = solver.best_feasible() {
        println!("Best solution found:");
        println!("  x   = [{:.6}, {:.6}]", best.flt()[0], best.flt()[1]);
        println!("  f0  = {:.6}", best.ova()[0]);
    }

    if SAVE_FIGURE {
        let (x, y, z) = generate3d(-10.0, 10.0, -10.0, 10.0, 101, 101, cross_in_tray_f);
        let mut contour = Contour::new();
        contour.set_colormap_name("viridis");
        contour.draw(&x, &y, &z);

        let mut curve_pop = Curve::new();
        curve_pop
            .set_line_style("None")
            .set_marker_style("o")
            .set_marker_color("#1862ab")
            .set_marker_size(4.0);
        curve_pop.points_begin();
        for sol in solver.solutions() {
            curve_pop.points_add(sol.flt()[0], sol.flt()[1]);
        }
        curve_pop.points_end();

        let mut curve_best = Curve::new();
        curve_best
            .set_line_style("None")
            .set_marker_style("*")
            .set_marker_color("#e03131")
            .set_marker_size(12.0);
        curve_best.points_begin();
        if let Some(best) = solver.best_feasible() {
            curve_best.points_add(best.flt()[0], best.flt()[1]);
        }
        curve_best.points_end();

        let mut plot = Plot::new();
        plot.add(&contour);
        plot.add(&curve_pop);
        plot.add(&curve_best);
        plot.set_labels("$x_0$", "$x_1$");

        let out_dir = std::env::temp_dir().join("evolution");
        std::fs::create_dir_all(&out_dir).map_err(|_| "failed to create output directory")?;
        let path = out_dir.join("cross_in_tray.svg");
        plot.save(&path)?;
        println!("Plot saved to {}", path.display());
    }

    Ok(())
}
