# LeanVM binary-field App benchmark

[Local validation and metering receipts](LOCAL-RESULTS.md)

This standalone experiment runs the original LeanVM verifier with the native
OpenVM binary-field multiply instructions and the original native Keccak-f path.
It uses OpenVM v2.0.0 at `15a7ab6baed03d75050dbef2bbad4b4e98fb8dba`,
the frozen LeanVM program and proof fixtures, and the base SDK VM configuration
and 100-bit App parameters from the frozen baseline PK. Both measured arms
use six Rayon threads and a 2 GiB segmentation threshold.

The guest patch routes runtime `K * K`, `E * E` and `E * K` only on
`target_os = "zkvm"` with the `native-binary` feature. The field descriptors
are `K = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1)` and
`E = K[y]/(y² + x y + 1)`, with little-endian `c0, c1` coefficient order.
Squaring, `Scaled` table construction and lookups, and the specialized `times_x`
shift stay in software. Host arithmetic and all verifier, transcript, proof,
bytecode and ordered-claim checks retain their original implementation.
The expected N128 aggregate authentication commitment is
`1e2fdbe9b3d0086a60f9a93157ae78720577bfc127cdf65c3d543bbcdaeb3526`.

## Materialize and build

Run from `openvm-binary-field/bench/leanvm`. Use Python 3.11 or newer, Git,
Rust 1.96.1 for the runner, and OpenVM's Jan 18 guest toolchain with `rust-src`.
Pass an absolute original checkout or archive path. The archive must contain
the exact N1 and N128 preflight inputs, including their original JSON byte
encoding, plus the frozen App artifacts at the paths below. The materializer
verifies the checked-in source/input hashes before copying files. It writes a
receipt under `work/source` and refuses to replace a previous materialization.
It reads the original repository as a file tree, so a Git checkout is optional.
A minimal transport archive can use the exact file list and the three frozen
App artifacts.

```sh
baseline=/absolute/path/to/openvm-leanSPHINCS
mkdir -p work
python3 materialize.py --list-baseline-files > work/baseline-files.txt
tar -C "$baseline" -czf "$PWD/work/baseline-inputs.tar.gz" -T "$PWD/work/baseline-files.txt" \
  v2-bench/openvm/app.pk v2-bench/openvm/app.vk \
  v2-bench/target/openvm/release/v2-comparison-guest.vmexe
```

```sh
baseline=/absolute/path/to/openvm-leanSPHINCS
python3 materialize.py --baseline "$baseline"
rustup toolchain install 1.96.1 --profile minimal --component rustfmt
rustup toolchain install nightly-2026-01-18 --profile minimal --component rust-src

# Use a CLI built at the pinned revision, or build it below.
cli="$baseline/target/openvm-v2-cli/bin/cargo-openvm"
./build-guest.sh "$cli"

cargo build --release --locked -j 6
runner="$PWD/target/release/leanvm-benchmark"
elf="$PWD/target/guest-build/riscv32im-risc0-zkvm-elf/release/v2-comparison-guest"
original="$baseline/v2-bench"
frozen="$original/results/freeze-v2/expected-exe.json"
binary="$PWD/work/binary-app"

"$runner" prepare --elf "$elf" --baseline-pk "$original/openvm/app.pk" \
  --baseline-expected-exe "$frozen" --out "$binary"
```

To build the pinned CLI from a network-connected machine, use a separate
checkout under this benchmark directory. The CLI builds the original SDK
configuration's moduli and secp256k1 init file and emits RV32 ELF.
The runner's `prepare` adds the binary-field transpiler and creates App-only keys.

```sh
git clone --no-checkout https://github.com/openvm-org/openvm.git work/openvm-upstream
git -C work/openvm-upstream checkout --detach 15a7ab6baed03d75050dbef2bbad4b4e98fb8dba
git -C work/openvm-upstream submodule update --init --recursive
cargo +nightly-2026-01-18 install --locked --path work/openvm-upstream/crates/cli \
  --root "$PWD/work/cli" --target-dir "$PWD/target/cli" \
  --no-default-features --features parallel,metrics --jobs 6
cli="$PWD/work/cli/bin/cargo-openvm"
```

## CPU preflight and metering

N1 contains 41 cases. N128 adds ten duplicate, deleted or reordered-claim
cases for 51 total. The runner checks every original expected commitment and
requires guest panic exit code 1 for each malformed input expected to fail.
Both pure execution and both meters check the original public output, including
zero padding. Binary row counts come from the executed segment meter and the
executor-to-AIR mapping. The three multiply opcodes each consume one row per
executed instruction. Setup instructions have separate rows. Static presence
is checked at transpilation.

```sh
"$runner" preflight --kind binary --pk "$binary/app.pk" --vk "$binary/app.vk" \
  --exe "$binary/guest.vmexe" --expected-exe "$binary/expected-exe.json" \
  --batch 1 --out work/preflight-n1
"$runner" preflight --kind binary --pk "$binary/app.pk" --vk "$binary/app.vk" \
  --exe "$binary/guest.vmexe" --expected-exe "$binary/expected-exe.json" \
  --batch 128 --out work/preflight-n128
"$runner" meter --kind binary --pk "$binary/app.pk" --vk "$binary/app.vk" \
  --exe "$binary/guest.vmexe" --expected-exe "$binary/expected-exe.json" \
  --batch 128 --out work/binary-meter-n128.json
"$runner" meter --kind baseline --pk "$original/openvm/app.pk" --vk "$original/openvm/app.vk" \
  --exe "$original/target/openvm/release/v2-comparison-guest.vmexe" \
  --expected-exe "$frozen" --batch 128 --out work/baseline-meter-n128.json
```

## Replay the CUDA segmentation model on a CPU

From `bench/leanvm`, build the CPU runner and use the frozen artifacts and the
original CUDA timing receipts. Each replay runs a single segmented interpreter
pass and checks its public output and every segment's instruction count. A
boundary mismatch produces a JSON report with the differences and a nonzero
exit status. Use a fresh output path for each run.

```sh
cargo build --release --locked -j 6
runner="$PWD/target/release/leanvm-benchmark"
original=/absolute/path/to/openvm-leanSPHINCS/v2-bench
frozen="$PWD/work/source/v2-bench/results/freeze-v2/expected-exe.json"
binary="$PWD/work/binary-app"
reference="$PWD/results/rtx3090-20261208/raw/gpu-n128"
out="$PWD/work/gpu-segmentation-replay"
mkdir -p "$out"

replay_baseline() {
  "$runner" gpu-model-meter --kind baseline --pk "$original/openvm/app.pk" \
    --vk "$original/openvm/app.vk" \
    --exe "$original/target/openvm/release/v2-comparison-guest.vmexe" \
    --expected-exe "$frozen" --batch 128 --case "$1" \
    --reference-timing "$reference/$2/timing.json" --out "$out/$3.json"
}

replay_baseline direct n128-baseline-direct direct
"$runner" gpu-model-meter --kind binary --pk "$binary/app.pk" --vk "$binary/app.vk" \
  --exe "$binary/guest.vmexe" --expected-exe "$binary/expected-exe.json" \
  --batch 128 --case aggregate-native --reference-timing "$reference/n128-binary-2/timing.json" \
  --out "$out/binary.json"
replay_baseline aggregate-native n128-baseline-1 baseline-aggregate
```

The JSON includes frozen artifact hashes, the protocol and per-AIR model
parameters, segment starts and trace heights, and raw upstream events. The
[N128 replay report](results/gpu-segmentation-replay/REPORT.md) documents the
observed triggers, source audit, and checksummed run receipts.

## CUDA comparison

Build on the CUDA host and use the same runner binary for both arms. The
runner's CPU build also checks with `nightly-2026-01-18`, the original CUDA
benchmark toolchain. For an RTX 3090, use the following commands.

```sh
CUDA_ARCH=86 cargo +nightly-2026-01-18 build --release --locked --features cuda -j 6
python3 run-gpu.py --runner "$runner" \
  --baseline-pk "$original/openvm/app.pk" --baseline-vk "$original/openvm/app.vk" \
  --baseline-exe "$original/target/openvm/release/v2-comparison-guest.vmexe" \
  --baseline-expected-exe "$frozen" --binary-artifacts "$binary" \
  --controls --out results-local
```

You can transfer an existing `work/binary-app` directory with its
`preparation.json`, `expected-exe.json`, ELF, and source receipt. The generated
App artifacts are independent of the host architecture. Materialize the frozen
input cases and build the CUDA runner on the target host.

Use a new output directory for each invocation. The runner uses the original
frozen baseline PK, VK and executable bytes and independently checks their
hashes. For the native-binary variant, preserve the `prepare` output together
with the measured receipts. Each proof is verified on CPU against the known
VK and executable commitment and checked against the frozen host-derived
public output. The saved proof uses the SDK's bitcode encoding. Each command
runs in a fresh process. The default sequence uses one N1 proof per variant
and three N128 proofs per aggregate variant with alternating pair order.
`--controls` adds one N128 direct and one N128 ECDSA proof from the original
VM executable. Omit the flag for aggregate-only comparisons.

For an individual run, use `leanvm-benchmark prove` with the same artifact
flags as `meter`, plus `--device cuda`, `--batch 1|128`,
`--case aggregate-native|direct|ecdsa` and a new `--out` directory.
Use `--device cpu` for a local App proof.

## Validate one N128 full-GPU proof

From `bench/leanvm` on the CUDA host, use the materialized `work/source`
inputs and the existing frozen `work/binary-app` artifacts. Both binary CUDA
backends use the same App keys, executable, receipt, and input. The example
builds for an RTX 3090 and writes to a fresh output directory.

```sh
CUDA_ARCH=86 cargo +nightly-2026-01-18 build --release --locked --features cuda -j 6
runner="$PWD/target/release/leanvm-benchmark"
binary="$PWD/work/binary-app"

"$runner" prove --device cuda --kind binary --binary-backend full-gpu \
  --pk "$binary/app.pk" --vk "$binary/app.vk" --exe "$binary/guest.vmexe" \
  --expected-exe "$binary/expected-exe.json" --batch 128 --case aggregate-native \
  --out "$PWD/work/full-gpu-n128"
```

The runner verifies the proof on CPU against the frozen VK, executable
commitment, and public output before saving `proof.bin`. The `timing.json` receipt
records `verified: true`, `binary_backend: "full-gpu"`, whole trace-generation
wall time, synchronized `BinaryAir` wall intervals, and `gpu_chip_samples`.
For a same-host hybrid control, use the same command with
`--binary-backend hybrid --out "$PWD/work/hybrid-n128"`. Omitting
`--binary-backend` also selects `hybrid` for binary CUDA proofs.

The [RTX 3090 full-GPU validation report](results/rtx3090-full-gpu-20261208/REPORT.md)
records one same-host pair. To reproduce it with the frozen artifacts on the
CUDA host, build into `/root/build` and run the
[bounded pair script](scripts/run-n128-pair.py) from `bench/leanvm` with Python
3.11 or newer. Use a fresh output path.

```sh
export CARGO_TARGET_DIR=/root/build
CUDA_ARCH=86 cargo +nightly-2026-01-18 build --release --locked --features cuda -j 6
python3 scripts/run-n128-pair.py --out work/n128-pair
```

## Reproduce the results report

The [RTX 3090 N128 report](results/rtx3090-20261208/REPORT.md) uses the raw
receipts in `results/rtx3090-20261208`. From `bench/leanvm`, regenerate
`REPORT.md` and `analysis.json` in a new directory with Python 3.11 or newer.

```sh
evidence=results/rtx3090-20261208
raw="$evidence/raw"
mkdir -p work
python3 analyze-gpu.py \
  --gpu-results "$raw/gpu-n128" \
  --native-host "$raw/native-n128/host.json" \
  --baseline-receipt "$raw/baseline-expected-exe.json" \
  --binary-receipt results/local/binary-expected-exe.json \
  --historical-gpu "$raw/historical-rtx3090-measurements.json" \
  --backend-log "$raw/cuda-dense-test.log" \
  --backend-log "$raw/cuda-proof-smoke.log" \
  --remote-verification "$raw/remote-verification.json" \
  --archive-receipt "$evidence/archive-receipt.json" \
  --download-verification "$evidence/download-verified.json" \
  --cleanup-receipt "$evidence/cleanup.json" \
  --cost-receipt "$evidence/cost.json" \
  --out work/reanalysis
```

Omit the archive, download, cleanup, and cost flags together to generate the
report without rental closeout. The analysis cross-checks the receipts for
29 measured source files, ten proof-file rehashes, and six fresh inner proof
and input bindings. The CUDA runner performed SDK cryptographic verification
of the GPU-produced proofs on CPU and checked the known verifying key,
executable commitment, and expected public output.

## Measurements and provenance

- `execution_and_proving.proving_wall_ns` runs from VM reset through construction
  of the public-values Merkle proof. It includes metering, per-segment
  initial memory transfer and Merkle tree construction, CPU preflight and
  record creation, full trace generation, STARK proving, and public-output
  proof construction. The legacy `initial_memory_upload_ns` field covers
  both initial memory transfer and GPU Merkle tree construction through the
  completion barrier. [Pinned OpenVM source](https://github.com/openvm-org/openvm/blob/15a7ab6baed03d75050dbef2bbad4b4e98fb8dba/crates/vm/src/system/cuda/memory.rs#L77-L108)
- `stark_prove_ns` times `engine.prove` through device synchronization.
  `full_trace_generation_ns` times the entire proving-context generation
  through synchronization. The boundaries follow upstream
  `VmInstance::prove_continuations` in `crates/vm/src/arch/vm.rs` around line 1097.
- For binary CUDA runs, `binary_backend` identifies the trace-generation
  backend. Both backends record `binary_chip_wall_intervals_ns` for the
  synchronized `BinaryAir` calls. Full-GPU receipts omit `hybrid_chip_samples`.
- In hybrid runs, `hybrid_chip_samples` contains per-opcode, per-segment rows,
  CPU trace-fill, record conversion, transpose, prior stream wait, completed
  H2D and byte measurements. Completed H2D measures blocking host wall time
  and can include queued work on the shared stream. It also includes allocation
  and staging.
- In full-GPU runs, `gpu_chip_samples` records each nonempty binary trace
  submission. The runner checks each opcode's total against metered rows and
  each segment's sample count against its `BinaryAir` spans. `record_bytes` and
  `reduction_mask_bytes` count bytes submitted for host-to-device upload.
  `trace_bytes` measures the padded matrix generated on the GPU. These sizes
  can be summed across samples. Elapsed wall time comes from the synchronized
  spans.
- `remaining_trace_generation_ns` is the synchronized all-chip wall time
  less the wall intervals of the serial binary-chip calls, with a barrier
  before each timed binary-chip interval. It includes other chips, framework
  overhead and synchronization, and can include CPU work. The phase barriers
  can change overlap.
  The baseline has no binary-chip intervals.
- Setup, artifact/input loading, proof verification and serialization are
  recorded separately. The process receipt includes startup and output
  and records user and system CPU seconds and peak RSS from `wait4`.
  Metered trace cells and instructions are deterministic workload measures.
  The segmentation threshold controls the metered backend allocation estimate.
- Each run saves raw `nvidia-smi` memory samples in a CSV and peak sampled MiB
  per GPU UUID in the process receipt. The sampler runs once per second and
  measures whole-card usage, including other processes. Brief spikes can
  fall between samples. Sampler errors are recorded with any partial samples.
- The earlier RTX 3090 run reported an internal `app_prove` time of 208 s
  and CLI wall time of 211.915 s for one N128 aggregate-native sample.
  Use the fresh paired samples for comparisons. This benchmark measures App
  proof generation and verification with a fixed inner proof fixture. Inner
  generation, recursive aggregation and SNARK costs require separate data.

`source-inputs.json` pins the baseline file hashes. `native-field.patch` is
the complete change to guest sources and manifests. The materialization
preserves the original MIT and Apache-2.0 licenses, verifier provenance and
earlier diffs, fixture and program manifests, and leanSPHINCS license files.
`guest.Cargo.lock` and `Cargo.lock` lock the guest and host separately.
OpenVM license notices for the adapted continuation loop are under `licenses/openvm`.

`vast-cli.sh` is an optional launcher for the installed Vast CLI. Set
`VAST_API_URL=https://cloud.vast.ai` to set the default API URL. Any explicit
`--url` supplied to the CLI takes precedence. The launcher accepts
`VAST_PYTHON` and an optional literal `VAST_CONNECT_IP` for resolution of
`console.vast.ai`. Pass its absolute path to the watchdog with `--vastai`.
