# AGENTS.md

Notes for automated agents and contributors working in `evolution`.

## Project Overview

`evolution` is an idiomatic Rust library for differential evolution and hybrid genetic optimization, implementing the algorithms published in Pedroso, Bonyadi, and Gallagher (Applied Soft Computing, 2017).

## Strict Conventions

- **Safety**: `#![forbid(unsafe_code)]` is enforced crate-wide.
- **Zero panics**: `unwrap()`, `expect()`, `panic!()`, and `todo!()` are denied in library code via Clippy. Return `Result<T, StrError>` instead.
- **Documentation**: `#![warn(missing_docs)]` requires doc comments on all public types and functions.
- **Mathematical naming**: Mathematical symbols follow `russell` style (`aa`, `bb`, `pp`, `ff`, `ii`, `kk` for mathematical entities).
- **Spelling**: American English is mandatory across all code, comments, documentation, and commit messages. Run `bash zscripts/check-american-english.bash .` to verify.
- **No absolute paths**: Never hard-code developer filesystem paths into any source or configuration files.

## Build and Verification

Run the comprehensive script before submitting changes:

```bash
bash zscripts/all.bash
```

Individual checks:

```bash
# American English spell-check
bash zscripts/check-american-english.bash --allow zscripts/spelling-allow.txt --exclude data .

# Formatting check
cargo fmt --all -- --check

# Clippy lints
cargo clippy --all-targets

# Unit and integration tests
cargo test

# Documentation warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# WebAssembly compatibility
cargo check --target wasm32-unknown-unknown
cargo check --target wasm32-wasip1

# Code coverage (per-line DA: count)
cargo llvm-cov --lcov --output-path lcov.info
bash /path/to/check-coverage.bash lcov.info 95
```

## Deliberately Uncovered Code

The 95% gate counts source lines, so what is left uncovered is an explicit design decision.

Measured with `cpmech/rust-cov`: workspace **3,805 / 3,837 lines = 99.17%**, 32 missed.

| where | missed | why |
|---|---|---|
| `src/solver.rs` | 10 | Sequential fallback loops when parallel execution is disabled or on WebAssembly targets, and error returns on user evaluation callbacks |
| `src/group.rs` | 6 | Error returns when user objective callbacks return error during generation evaluation, and empty subpopulation guard |
| `src/metrics.rs` | 6 | Defensive bounds checking when individual arrays have disparate lengths, empty front fallback in internal scratch, and empty comment filter in reference test parser |
| `src/generators.rs` | 4 | Closing blocks of zero-variable configurations (`n_flt == 0`, `n_int == 0`) and unused closure parameter in unit test mock problem |
| `src/output.rs` | 3 | Empty objective slice checks when recording generation solutions |
| `src/individual.rs` | 2 | Capacity reallocation branch during `clone_from` when resizing out-of-range constraint buffers |
| `src/stats.rs` | 1 | Multi-objective summary line formatting for non-zero index in `MultiStats` display |

