#!/bin/sh
# Builds engine/fdfd.wasm from this crate (rustup target wasm32-unknown-unknown).
# wasm-opt (binaryen) is used when it is on the PATH.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown
out=../engine/fdfd.wasm
cp target/wasm32-unknown-unknown/release/fdfd.wasm "$out"
if command -v wasm-opt >/dev/null 2>&1; then wasm-opt -O3 --enable-simd "$out" -o "$out"; fi
ls -l "$out"
