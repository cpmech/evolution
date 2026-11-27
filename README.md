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
use evolution::{Config, NoArgs, Problem};

// Define a 2D sphere optimization problem: min x0^2 + x1^2
let problem = Problem::new_continuous(
    &[-5.0, -5.0],
    &[5.0, 5.0],
    1,
    0,
    0,
    |f, _g, _h, x, _args: &mut NoArgs| {
        f[0] = x[0] * x[0] + x[1] * x[1];
        Ok(())
    },
)?;

let mut config = Config::new();
config.set_n_sol(40).set_t_max(100);

assert_eq!(problem.nf(), 1);
assert_eq!(problem.n_flt(), 2);
assert_eq!(config.n_sol(), 40);
# Ok::<(), evolution::StrError>(())
```
