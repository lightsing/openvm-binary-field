# OpenVM binary-field extension

This workspace adds native characteristic-two multiplication to the OpenVM v2 CPU interpreter and BabyBear Poseidon2 prover. It supports polynomial-basis fields of degree 64 or 128 and quadratic towers over a configured degree-64 base. The default backend uses CPU proving. The optional `cuda` feature enables full CUDA and hybrid binary-field trace generation with OpenVM’s CUDA engine. The host executes the guest and prepares its execution records for both backends. AOT and tail-call dispatch are outside this implementation.

The manifests pin OpenVM v2.0.0 to commit `15a7ab6baed03d75050dbef2bbad4b4e98fb8dba`. The lockfiles record transitive revisions, including stark-backend `16d60de724c21dcadfde7d8315a1db507e5832d7`. The repository builds independently of any other checkout.

## Guest declarations and SDK configuration

```rust
use openvm_binary_field_guest::{binary_extension_declare, binary_field_declare};

openvm::init!();

binary_field_declare! { pub struct Lean64 { degree: 64, tail: 0x1b } }
binary_field_declare! { pub struct Poly128 { degree: 128, tail: 0x87 } }
binary_extension_declare! {
    pub struct Lean128 { base: Lean64, tail: 0x1b, coefficients: [1, 2, 1] }
}
```

A polynomial declaration represents GF(2)[x] modulo the monic polynomial `x^degree + tail`. Bit `i` is the coefficient of `x^i`. A quadratic declaration represents GF(2^64)[y] modulo `y² + a y + b` with coefficients `[b, a, 1]`. The declaration's base type must have the supplied base tail and satisfy the aligned eight-byte base field contract.

Values use fixed little-endian bytes and four-byte alignment. A tower value stores its constant coordinate first and its linear coordinate second. Degree-128 polynomial values and quadratic tower values have distinct descriptors and coefficient representations. The guest exposes byte and bit constructors, multiply and multiply-assign, square via multiplication, and tower multiply-by-base. Native multiply calls pass pointers to fixed-size storage and perform no guest heap allocation or per-call serialization.

Construct `BinaryVmConfig` with an ordered list of `Field` values, including the base of every tower. The constructor and deserializer reject invalid degrees, noncanonical tails or coefficients, reducible definitions, duplicate descriptors, missing bases, and lists longer than 32 fields. Degree 64 and 128 use Rabin irreducibility checks. Quadratics require `a != 0` and `Tr(b / a²) = 1` in the configured base. Literal spellings such as `27`, `0x1b`, and `0b11011` share one descriptor identity.

Use `GenericSdk<BabyBearPoseidon2CpuEngine, BinaryCpuBuilder>` with this configuration. Naming the CPU engine explicitly also supports builds where the SDK’s `cuda` feature selects a different default engine. Its transpiler combines the binary-field decoder with RV32IM and OpenVM I/O. The SDK calls `InitFileGenerator` to write `openvm_init.rs`, which the guest includes with `openvm::init!()`. The generated bindings map each canonical descriptor to its index in the configuration. See the [guest](example-guest/src/main.rs) and [SDK proof driver](extension/examples/prove.rs).

## Experimental instruction ABI

The pinned OpenVM revision leaves RISC-V custom-1 opcode `0x2b` with `funct3 = 4` available. This extension uses that R-type encoding. The five-bit configuration index occupies the high five bits of `funct7`. The low two bits select the operation, and the VM opcode is `0x1000 + funct7`. The experimental VM class spans `0x1000..=0x107f`.

| Low bits | Operation | `rd` | `rs1` | `rs2` |
| --- | --- | --- | --- | --- |
| 0 | `MUL` | Output pointer | Left pointer | Right pointer |
| 1 | `SETUP` | `x0` | 32-byte descriptor pointer | `x0` |
| 2 | `MUL_BASE` | 16-byte output pointer | 16-byte tower pointer | 8-byte base pointer |
| 3 | Reserved | | | |

The transpiler rejects reserved operations, unconfigured indices, mixed multiplication on polynomial fields, and malformed setup register operands. The executors also validate the transpiled operands. Pointer registers contain byte addresses; all payload accesses use aligned four-byte memory transactions. Each full range must fit in the configured heap. The executor and AIR read both operands before writing any output, including when the output overlaps either input.

The 32-byte descriptor uses a one-byte kind tag followed by seven zero bytes. Polynomial tags 1 and 2 indicate degree 64 and degree 128. Their little-endian tail occupies bytes 8–23 and bytes 24–31 are zero. The high eight bytes of a degree-64 tail are zero. Tower tag 3 uses bytes 8–15, 16–23, and 24–31 for the base tail, `b`, and `a`, respectively. The monic leading coefficient is implicit in each kind.

## AIR and binding

Each configured operation has its own AIR. The memory and execution bridges bind the row to the committed instruction, pointer registers, input bytes, output bytes, and their access timestamps. The AIR constrains aligned in-bounds heap addresses and reconstructs each arithmetic byte from boolean coefficient bits.

For each raw product coefficient, the AIR enforces `Σ a_i b_j = bit + 2q` for pairs with `i + j = k`. The same parity equation reduces the raw bits through a fixed linear map derived from the configured polynomial. Tower multiplication uses four base convolutions and folds the contribution of `y² = a y + b` into that map. Mixed multiplication uses two base convolutions. The variable-range checker bounds the product quotients to seven bits and reduction quotients to eight bits. The respective integer sums are at most 128 and 508, so BabyBear field wraparound cannot satisfy an incorrect parity equation.

On first use, each safe guest type runs `SETUP` with its own embedded descriptor and sets its guest-memory flag after success. The setup AIR uses the configured descriptor as the expected contents of its actual memory reads. The arithmetic AIR also fixes the field independently on every call. A hand-written guest can invoke configured opcodes directly, so application verification uses the intended configuration's verification key and expected executable commitment. OpenVM's executable commitment binds the program and initial memory image, and the application proof authenticates the public values. The SDK example tests all three bindings.

## Reproduce

The verified host toolchain is Rust 1.96.1. Guest builds use `nightly-2026-01-18` with `rust-src` for `riscv32im-risc0-zkvm-elf`. Install the toolchains if needed and run these commands from the repository root.

```sh
rustup toolchain install 1.96.1 --profile minimal --component rustfmt
rustup toolchain install nightly-2026-01-18 --profile minimal --component rust-src

cargo fmt --all -- --check
cargo fmt --manifest-path example-guest/Cargo.toml -- --check
cargo build --workspace --locked --offline -j6
cargo check --workspace --all-targets --locked --offline -j6
RAYON_NUM_THREADS=6 RUST_TEST_THREADS=1 cargo test --workspace --locked --offline -j6

RAYON_NUM_THREADS=6 RUST_TEST_THREADS=1 cargo test --locked --offline -j6 \
  -p openvm-binary-field --example prove -- --nocapture
```

The last command reruns only the SDK proof example and prints its authenticated output. These host commands were validated on an Apple Silicon host with cached dependencies. Omit `--offline` on a fresh machine so Cargo can fetch them.

## Validation results

Formatting, the workspace build, and the all-targets check passed. All nine workspace tests passed, including the SDK example. The tests cover independent bit-serial arithmetic over random and edge operands, dense high-degree tails and nontrivial tower coefficients in the AIR, malformed configuration and instruction encodings, and in-place memory behavior. The mixed-width proof reads an eight-byte base operand ending at the heap boundary while writing an output that partially overlaps the tower input. The adversarial STARK tests reject modified input, product, quotient, output, pointer, and setup witnesses, including a quotient that compensates for a changed product bit modulo BabyBear.

The example compiled the real RV32 guest and confirmed the custom multiply, mixed multiply, and setup opcodes after transpilation. Its unmetered and metered runs agreed. One CPU application proof verified under OpenVM's 100-bit application parameter profile, `app_params_with_100_bits_security(MAX_APP_LOG_STACKED_HEIGHT)`. That profile has upstream circuit and trace-size assumptions. The verification-key reorder and changed executable commitment were rejected.

| Proven operation | Public result in hexadecimal |
| --- | --- |
| 64-bit polynomial multiplication | `48827ab55d976fa0` |
| 128-bit polynomial multiplication | `72d8e4735ff5c975278db1260aa09c20` |
| Quadratic multiplication, constant then linear | `c0bfb9979d9da79e`, `88a0128ff950a65e` |
| Mixed multiplication, constant then linear | `48827ab55d976fa0`, `150f7d66b4aedc81` |

The proof exposes these values as little-endian bytes followed by eight zero bytes, for a total of 64 authenticated bytes.

## GPU backends

### Full CUDA trace generation

Enable `openvm-binary-field/cuda` and use
`GenericSdk<BabyBearPoseidon2GpuEngine, BinaryGpuBuilder>` to generate binary-field traces
on CUDA. Metered execution and preflight run on the host. Each nonempty binary-field chip
uploads the used bytes of its `DenseRecordArena`. The CUDA kernel writes the column-major
device matrix directly, including memory timestamp auxiliaries, arithmetic witness columns,
inactive adapter columns, and zero padding.

Each CUDA thread processes one record, so adjacent threads write adjacent rows within a column.
The kernel computes the convolution sums with population counts and keeps the raw product bits
packed for the configured reduction. Rust derives the reduction masks from the same arithmetic
plan used by the AIR and caches the device masks per chip after its first nonempty multiplication.
This supports every polynomial tail and quadratic coefficient set accepted by `BinaryVmConfig`.

Trace generation and its range-check requests run on the stream of OpenVM’s shared GPU range
checker. That checker consumes the counts after the producer chips and clears them for reuse.
Device allocations follow OpenVM’s stream-ordered lifetimes. Copy sources remain alive until an
ordered host callback releases them. The callbacks only release host allocations, and the kernel
is submitted without an explicit synchronization. CUDA can stage pageable host memory during
upload. [CUDA runtime synchronization behavior](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/api-sync-behavior.html)

The build uses the pinned `openvm-cuda-builder` and the headers exported by `openvm-cuda-common`.
It works from a standalone checkout with Cargo dependencies and the CUDA toolkit installed.

Call `reset_gpu_metrics()` while the prover is idle to enable size sampling and clear the
samples. `snapshot_gpu_metrics()` returns opcode, prover and segment identifiers, used rows,
padded dimensions, record upload bytes, reduction-mask upload bytes, and resident trace bytes.
Empty calls produce no samples and require no device allocation. These metrics describe
submitted work and sizes. Measure elapsed device work with an explicit synchronization at
the boundaries of the measured phase. Compare performance using measurements from the
intended workload and device.

### Hybrid GPU backend

Enable `openvm-binary-field/cuda` and use
`GenericSdk<BabyBearPoseidon2GpuEngine, BinaryHybridGpuBuilder>`.
This builder uses OpenVM’s GPU system and RV32IM chips. Binary-field preflight writes
`DenseRecordArena` records. At trace-generation time each binary-field chip converts its records
to a padded `MatrixRecordArena`, runs the existing CPU filler, transposes the resulting trace,
and uploads the column-major matrix to the prover’s explicit CUDA stream. Empty arenas produce
empty device contexts. The AIR, descriptor encoding, guest code, and instruction classes are shared
with the CPU backend.

The binary-field CPU filler uses the CPU component of OpenVM’s hybrid GPU range checker.
OpenVM runs dependent chips before that range checker, which merges the CPU multiplicities with
GPU-generated multiplicities. Its CPU counters drain through atomic swaps and its GPU buffer is
cleared after trace generation. The hybrid extension rejects a GPU range checker that has no CPU
component. The GPU example proves twice with the same prover instance to exercise counter reuse.

CUDA types come through the pinned OpenVM re-exports, including
`openvm_circuit::openvm_cuda_backend`. The lockfile records their stark-backend revision.
Upstream dependency build scripts compile the system, RV32IM, range-checker, and prover kernels.
The hybrid binary-field filler uses the CPU and OpenVM’s matrix upload helper.

### Compose an existing VM configuration

For a configuration containing an existing `SdkVmConfig`, append the three components in the
same order as the binary-field extension appears in the full AIR inventory.

1. Extend the existing executor inventory with
   `BinaryExecution::new(&fields, system_config)`. Its executor type is `BinaryExecutor`,
   which supports both matrix and dense record arenas. Call `inventory.extend::<F, _, _>(&extension)`
   with an enum that contains the original executor and `BinaryExecutor`.
2. Call `air_inventory.start_new_extension()`, then
   `fields.extend_circuit(&mut air_inventory)` through `VmCircuitExtension`.
3. Construct the original configuration’s GPU chips and call
   `BinaryGpuProverExt.extend_prover(&fields, &mut chip_inventory)` for CUDA trace generation.
   Use `BinaryHybridGpuProverExt` (also exported as `BinaryHybridProverExt`) for the hybrid
   backend, or `BinaryCpuProverExt` when extending a CPU inventory.

The execution extension constructor receives the actual system configuration so bounds match
the AIR configuration. The public prover append methods are inherent methods. The composite
configuration must also append `BinaryTranspiler(fields.clone())` and include binary-field
initialization in its `InitFileGenerator` output. A configuration wrapping `BinaryVmConfig`
can delegate these steps to it, then append Keccak or other extensions.

### Hybrid timing API

`reset_hybrid_metrics()` clears the process-wide sample list.
`snapshot_hybrid_metrics()` returns a clone of completed `HybridTraceMetrics` samples and supports
`serde_json::to_string`. Reset before a run while all proof generation is idle, and take the final
snapshot after the runner has synchronized its prover stream.

Every sample identifies `prover_instance_id`, `segment_index`, `field_index`, `opcode`, and
`operation`. A prover instance ID belongs to one invocation of the binary-field prover extension.
Segment indices start at zero for each constructed chip and count its trace-generation calls,
including empty arenas. One sample aggregates all operations for that chip invocation; storage grows
with chip/segment invocations rather than instruction count. Reset between benchmark runs. Resetting samples preserves those identities and counters. Samples from
concurrent prover instances can be distinguished by their instance IDs.

| Metric | Meaning |
| --- | --- |
| `rows_used` | Native operations recorded before padding |
| `width`, `height` | AIR columns and padded trace rows, with height zero for an empty arena |
| `record_bytes` | Used dense-record payload bytes |
| `trace_bytes` | Padded matrix bytes uploaded, equal to width × height × 4 |
| `trace_phase_wall_ns` | Whole binary chip trace call through completed upload, including prior-stream wait |
| `record_conversion_ns` | Host wall time for matrix allocation and dense-record conversion |
| `cpu_tracegen_ns` | Host wall time for the CPU filler, padding, and range-check requests |
| `row_to_column_ns` | Host wall time for the matrix transpose |
| `pre_upload_wait_ns` | Stream synchronization before starting the upload timer |
| `completed_h2d_ns` | Blocking host wall time from transfer initiation through completed upload |

The pinned upload helper synchronizes its stream before returning, and the hybrid chip explicitly
synchronizes again before closing the measurement. `completed_h2d_ns` includes device allocation,
host staging, submission, and completion overhead. Prior queued stream work is accounted for by
`pre_upload_wait_ns`. Other chips can enqueue work on the shared stream after that initial wait;
such work can also extend `completed_h2d_ns`. This is blocking wall time through upload completion,
not pure H2D copy time. No CUDA-event copy interval is currently recorded.

These samples cover binary-field work. They exclude system and RV32 trace generation, range-checker
trace generation, executable commitments, and the GPU engine’s proof phase. Summing per-chip times
gives sums of wall intervals, which can overlap across concurrent provers. For a proof-phase
measurement the external runner must synchronize the engine stream immediately before and after
`engine.prove(...)`; timing `AppProver::prove` also includes execution and trace generation.

### CUDA validation

A Linux CUDA toolkit and compatible NVIDIA driver are required. The CUDA host and RV32 guest
builds below use `nightly-2026-01-18`. The locked CPU workspace also passed all-targets checking
with this host toolchain (`rustc 1.94.0-nightly`, commit `fe98ddcfc`).

#### Full CUDA backend

Validation passed on an AMD EPYC 7742 host with an NVIDIA RTX 3090, NVIDIA driver 615.71.09,
CUDA 12.9.1, and `nightly-2026-01-18`. The backend ran metered execution and preflight on the CPU
and generated the binary-field traces on the GPU.

- **Trace parity.** Every CPU and CUDA trace cell and every raw GPU range-count bin matched
  across setup and multiplication, including dense fields, a tower with nontrivial coefficients,
  overlapping operands, boundary addresses and timestamps, and padded heights. The test also
  verified counter isolation and reuse with both pure GPU and hybrid range checkers.
- **Compute Sanitizer.** The same parity test passed under `compute-sanitizer --tool memcheck`
  with zero reported errors.
- **Application proofs.** The real RV32 guest ran every binary-field operation. Two proofs from
  the same GPU prover verified on the CPU under the intended verification key and executable
  commitment, with independently specified public values. Verification rejected a changed
  executable commitment and a reordered field configuration. The example emitted 14 trace samples.

Run the trace and proof tests from the repository root.

```sh
RAYON_NUM_THREADS=6 RUST_TEST_THREADS=1 cargo +nightly-2026-01-18 test --release --locked -j6 \
  -p openvm-binary-field --features cuda --lib \
  full_gpu_traces_match_cpu_and_reset_range_counts -- --nocapture
RAYON_NUM_THREADS=6 RUST_TEST_THREADS=1 cargo +nightly-2026-01-18 test --release --locked -j6 \
  -p openvm-binary-field --features cuda --example prove_full_gpu -- --nocapture
```

The validation archive contains the
[trace parity log](bench/leanvm/results/rtx3090-full-gpu-20261208/raw/cuda-parity.log),
[Compute Sanitizer log](bench/leanvm/results/rtx3090-full-gpu-20261208/raw/cuda-memcheck.log), and
[application proof log](bench/leanvm/results/rtx3090-full-gpu-20261208/raw/cuda-proof.log).
The N128 comparison is documented in the
[full CUDA report](bench/leanvm/results/rtx3090-full-gpu-20261208/REPORT.md).

#### Historical hybrid backend

The following release-mode tests validated the hybrid backend. Run them from the repository root.

```sh
RAYON_NUM_THREADS=6 RUST_TEST_THREADS=1 cargo +nightly-2026-01-18 test --release --locked -j6 \
  -p openvm-binary-field --features cuda --lib \
  dense_records_match_matrix_trace_and_range_counts -- --nocapture
RAYON_NUM_THREADS=6 RUST_TEST_THREADS=1 cargo +nightly-2026-01-18 test --release --locked -j6 \
  -p openvm-binary-field --features cuda --example prove_gpu -- --nocapture
```

The dense-record compatibility test compares the filled CPU traces and range-check counts for setup,
64-bit multiplication, polynomial 128-bit multiplication, quadratic multiplication, and mixed
multiplication, including padding and in-place operands. With CUDA enabled it also uploads and
downloads every trace and compares every field element. The GPU example verifies two application
proofs on the CPU with the expected executable commitment and known public bytes. It also checks
the timing samples and rejects a reordered field configuration and a different executable.

Local CPU validation passed with the hybrid implementation present: formatting, all-targets checking
on Rust 1.96.1 and nightly January 18, and all nine tests including the CPU application proof.
CUDA execution was validated separately on a Ryzen 9 5950X host with an NVIDIA RTX 3090,
CUDA 12.9.1, NVIDIA driver 595.91.07, and `nightly-2026-01-18`.

The integration runner reported both CUDA tests above passing. The dense-record test passed
CPU/GPU matrix round-trip equality and range-count comparisons; its release build took 2 minutes
22 seconds. The GPU example produced two successful proofs using the same prover instance, with
CPU verification under the known verification key, expected executable commitment, and expected
public values. The changed-executable and reordered-configuration checks also passed. It emitted
14 metric samples covering setup and all four arithmetic cases over both invocations, with positive
completed-upload timings. These proofs use the same 100-bit application parameter profile as the
CPU example. The downloaded archive passed SHA verification. The passing
[dense-record CUDA test log](bench/leanvm/results/rtx3090-20261208/raw/cuda-dense-test.log) and
[two-proof GPU smoke log](bench/leanvm/results/rtx3090-20261208/raw/cuda-proof-smoke.log)
are archived with the benchmark results.

The standalone [LeanVM benchmark](bench/leanvm/README.md) documents composition with the original
SDK extensions and the comparison procedure. Its [local validation report](bench/leanvm/LOCAL-RESULTS.md)
records preflight and CPU metering results. The [historical hybrid RTX 3090 comparison report](bench/leanvm/results/rtx3090-20261208/REPORT.md)
records three verified N128 comparison pairs, direct leanSPHINCS and ECDSA controls, and the
CPU trace-generation, upload, memory-commitment, and GPU proof-phase measurements.
