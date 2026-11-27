# evolution

Differential evolution and hybrid genetic algorithms for constrained single- and multi-objective optimization.

`evolution` is a pure Rust optimization crate implementing the parameter-free Out-of-Range (OOR) hierarchical dominance framework, product-form crowding distance, genotype-distance niching tournaments, and island-based parallel execution grounded in the Applied Soft Computing (ASOC 2017) research by Pedroso, Bonyadi, and Gallagher.

## Key Features

- **Constrained Optimization**: Parameter-free Out-of-Range (OOR) hierarchical Pareto dominance handling arbitrary linear and nonlinear inequality and equality constraints without penalty multipliers.
- **Single and Multi-Objective**: Supports single-objective, bi-objective, three-objective, and many-objective problems with non-dominated front sorting and product-form crowding distance.
- **Mixed Variables**: Continuous (`f64`), general integer (`i64`), binary (`{0, 1}`), and permutation alleles.
- **Deterministic Parallelism**: Target-gated `rayon` support with deterministic per-group seeded PRNGs yielding bit-reproducible populations across native parallel and WebAssembly targets.
- **Zero Panics**: Pure Rust under `#![forbid(unsafe_code)]` with all errors propagated via `Result<T, StrError>`.

## Quick Example

```rust
use evolution::{Config, NoArgs, Problem, Solver};

// Define an unconstrained 2D optimization problem: min (1 + x0)^2 + x1^2
let problem = Problem::new_continuous(
    &[-5.0, -5.0],
    &[5.0, 5.0],
    1,
    0,
    0,
    |f, _g, _h, x, _args: &mut NoArgs| {
        f[0] = (1.0 + x[0]) * (1.0 + x[0]) + x[1] * x[1];
        Ok(())
    },
)?;

let mut config = Config::new();
config.set_n_sol(40).set_t_max(80).set_seed(1234);

let mut solver = Solver::new(&config, problem)?;
let mut args: NoArgs = 0;
let stats = solver.solve(&mut args, None)?;

assert!(stats.n_feasible > 0);
let best = solver.best_feasible().ok_or("solution should be found")?;
assert!(best.ova()[0] < 1.0e-3);
# Ok::<(), evolution::StrError>(())
```

## Graphical Examples

The `examples/` directory contains complete demonstrations using `plotpy`:

```bash
# 2D multimodal optimization with contour and candidate solution overlay
cargo run --release --example cross_in_tray

# ZDT1 bi-objective optimization with Pareto front and analytical comparison
cargo run --release --example zdt1_pareto

# DTLZ2 3D many-objective optimization on spherical Pareto surface
cargo run --release --example dtlz2_3d

# 10-bar and 36-bar structural truss topology optimization (weight vs. displacement)
cargo run --release --example truss_pareto

# Economic and emission dispatch (EED) with cubic fuel cost curves and loss matrix
cargo run --release --example eed_pareto
```

## Reference & Citation

The core algorithms and constraint-handling strategies implemented in this crate are described in:

- Paper PDF: [doc/pedroso-etal.2017.pdf](doc/pedroso-etal.2017.pdf)
- DOI: <https://doi.org/10.1016/j.asoc.2017.09.006>

```bibtex
@article{Pedroso2017,
  author  = {Pedroso, Dorival M. and Bonyadi, Mohammad Reza and Gallagher, Marcus},
  title   = {Parallel evolutionary algorithm for single and multi-objective optimisation: Differential evolution and constraints handling},
  journal = {Applied Soft Computing},
  volume  = {61},
  pages   = {995--1012},
  year    = {2017},
  doi     = {10.1016/j.asoc.2017.09.006}
}
```

