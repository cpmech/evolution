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
bash zscripts/check-american-english.bash --exclude data .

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
```
