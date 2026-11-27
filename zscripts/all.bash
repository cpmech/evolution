#!/usr/bin/env bash
set -euo pipefail
bash zscripts/check-american-english.bash --allow zscripts/spelling-allow.txt --exclude data .
cargo fmt --all -- --check
cargo clippy --all-targets
cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo check --target wasm32-unknown-unknown
cargo check --target wasm32-wasip1
