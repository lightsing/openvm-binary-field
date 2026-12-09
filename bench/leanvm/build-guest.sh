#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 /absolute/path/to/pinned/cargo-openvm" >&2
    exit 2
fi
case "$1" in
    /*) cli="$1" ;;
    *) echo "Pass an absolute cargo-openvm path" >&2; exit 2 ;;
esac
cd "$(dirname "$0")"
python3 materialize.py --check
source_dir="$PWD/work/source/v2-bench"
build_dir="$PWD/target/guest-build"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
OPENVM_RUST_TOOLCHAIN=nightly-2026-01-18 "$cli" openvm build \
    --manifest-path "$source_dir/guest/Cargo.toml" \
    --config "$source_dir/openvm.toml" \
    --target-dir "$build_dir" --locked --features native-binary --no-transpile
python3 materialize.py --check
echo "$build_dir/riscv32im-risc0-zkvm-elf/release/v2-comparison-guest"
