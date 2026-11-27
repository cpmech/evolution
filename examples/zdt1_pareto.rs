use evolution::{Config, Problem, Solver, StrError, calc_pareto_arc_length, calc_pareto_curve_error};
use plotpy::{Curve, Plot};

const SAVE_FIGURE: bool = true;

fn main() -> Result<(), StrError> {
    const N: usize = 30;
    let prob = Problem::new_continuous(&[0.0; N], &[1.0; N], 2, 0, 0, |f, _g, _h, x, _args| {
        f[0] = x[0];
        let sum: f64 = x[1..].iter().sum();
        let c0 = 1.0 + 9.0 * sum / ((N - 1) as f64);
        f[1] = c0 * (1.0 - (f[0] / c0).sqrt());
        Ok(())
    })?;

    let mut cfg = Config::new();
    cfg.set_n_sol(300).set_n_groups(6).set_t_max(500).set_seed(42);
    cfg.set_c_de(0.1)?;

    let mut solver = Solver::new(&cfg, prob)?;
    let mut args = ();
    let stats = solver.solve(&mut args, None)?;

    println!("{}", stats);

    let err = calc_pareto_curve_error(solver.solutions(), |f0| 1.0 - f0.sqrt()).ok_or("no feasible rank-0 solutions for error calculation")?;
    let l_ref = 5.0_f64.sqrt() / 2.0 + (5.0_f64.sqrt() + 2.0).ln() / 4.0;
    let l_norm = calc_pareto_arc_length(solver.solutions(), l_ref, None).ok_or("insufficient rank-0 solutions for arc length calculation")?;

    println!("Pareto front error E = {:.6e}", err);
    println!("Normalized spread   L = {:.6}", l_norm);

    if SAVE_FIGURE {
        let mut curve_ref = Curve::new();
        curve_ref.set_label("Analytical front").set_line_color("#e03131").set_line_width(2.0);
        curve_ref.points_begin();
        const N_PTS: usize = 200;
        for i in 0..N_PTS {
            let f0 = (i as f64) / ((N_PTS - 1) as f64);
            let f1 = 1.0 - f0.sqrt();
            curve_ref.points_add(f0, f1);
        }
        curve_ref.points_end();

        let mut curve_front = Curve::new();
        curve_front
            .set_label("Rank-0 solutions")
            .set_line_style("None")
            .set_marker_style("o")
            .set_marker_color("#1862ab")
            .set_marker_size(5.0);
        curve_front.points_begin();
        for sol in solver.pareto_front() {
            curve_front.points_add(sol.ova()[0], sol.ova()[1]);
        }
        curve_front.points_end();

        let mut plot = Plot::new();
        plot.add(&curve_ref);
        plot.add(&curve_front);
        plot.set_labels("$f_0$", "$f_1$");

        let out_dir = std::env::temp_dir().join("evolution");
        std::fs::create_dir_all(&out_dir).map_err(|_| "failed to create output directory")?;
        let path = out_dir.join("zdt1_pareto.svg");
        plot.save(&path)?;
        println!("Plot saved to {}", path.display());
    }

    Ok(())
}
