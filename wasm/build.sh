#!/usr/bin/env bash
# Build the engine: wasm/target/wasm32-unknown-unknown/release/pan_engine.wasm. Rust from RUST_HOME, else <workspace root>/.tools/rust, else the PATH.
set -euo pipefail
d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; r="${RUST_HOME:-$(dirname "$(dirname "$d")")/.tools/rust}"
[ -x "$r/bin/cargo" ] && export PATH="$r/bin:$PATH"
export CARGO_HOME="${CARGO_HOME:-$(dirname "$(dirname "$d")")/.tools/cargo}"
cd "$d"
case "${1:-wasm}" in
  wasm) nice -n 19 cargo build -j 2 --release --target wasm32-unknown-unknown ;;
  test) shift; nice -n 19 cargo test -j 2 --release "$@" ;;
  *) nice -n 19 cargo "$@" ;;
esac
