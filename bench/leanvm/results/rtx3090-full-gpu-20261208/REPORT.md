# LeanVM N128 full-GPU validation on an RTX 3090

In one same-host pair, full-GPU binary-field trace generation reduced observed
App proving wall from **97.314 s to 83.292 s** (14.023 s, or 14.4%). The
synchronized `BinaryAir` intervals accounted for 12.042 s of the difference.
Both proofs verified on CPU, used the same 111 segment boundaries, and reached
the same sampled VRAM peak of 5,174 MiB. [Pair summary](raw/n128-pair/pair.json)

## Workload and host

The bounded runner executed the frozen N128 `aggregate-native` case in two
fresh processes, full-GPU first and hybrid second. Both used the same runner
binary, App PK and VK, executable, input, six Rayon threads, 100-bit App
parameters, and a 2 GiB segmentation threshold. OpenVM was pinned to
`15a7ab6baed03d75050dbef2bbad4b4e98fb8dba`. The runner used Rust
`nightly-2026-01-18` and CUDA 12.9 for compute capability 8.6.
[Commands](raw/n128-pair/commands.json) · [Runner and input hashes](raw/n128-pair/sources.json) · [Build log](raw/bench-build.log) · [Toolchain receipt](raw/validation-sources.json)

The Linux host had two AMD EPYC 7742 sockets and an NVIDIA GeForce RTX 3090
with 24,576 MiB, driver `615.71.09`, and a 240 W power limit. This is one
fixed-order paired observation. Run-to-run variation and order effects are
unmeasured. The [earlier 5950X run](../rtx3090-20261208/REPORT.md) used a
different host and supplies historical context. [Environment](raw/n128-pair/environment.json)

## Stage timings

Values are in seconds. Segment stages are summed over all 111 segments.
The two indented rows partition full trace generation.
[Full-GPU timing](raw/n128-pair/full-gpu/timing.json) · [Hybrid timing](raw/n128-pair/hybrid/timing.json)

| Measurement | Full-GPU | Hybrid |
| --- | ---: | ---: |
| VM reset | 0.042370 | 0.066830 |
| Whole-guest metering | 1.145320 | 1.410716 |
| Initial memory transfer and GPU Merkle tree construction | 22.695407 | 22.965029 |
| CPU segment preflight | 17.148429 | 17.617263 |
| Full trace generation | 2.407499 | 14.634978 |
| ↳ Synchronized `BinaryAir` spans | 0.064198 | 12.105852 |
| ↳ Remaining trace generation | 2.343301 | 2.529126 |
| Synchronized STARK proving | 39.810005 | 40.612788 |
| Final public-values Merkle proof | 0.000055 | 0.000058 |
| Other App proving wall | 0.042725 | 0.006751 |
| **App proving wall** | **83.291810** | **97.314413** |
| Artifact and input loading | 1.362835 | 1.257449 |
| Prover setup | 0.619149 | 0.805801 |
| CPU verification and binding | 6.480921 | 6.553364 |
| Proof save and hash | 0.226672 | 0.227140 |
| **Process wall** | **93.330986** | **107.660113** |

Full-GPU moves binary trace generation to CUDA and retains CPU preflight for
guest execution and record construction. The initial-memory transfer, GPU
Merkle construction, and STARK proving still use the same OpenVM paths. In
the full-GPU run, initial memory and STARK proving together took 62.505 s
(75.0% of App proving wall). Full trace generation fell by 12.227 s in this
pair, with the binary spans accounting for most of that change. The two
proofs each reached 5,174 MiB in the one-second whole-device samples. These
samples can miss brief peaks. [Full-GPU process and VRAM](raw/n128-pair/full-gpu-process.json) · [Hybrid process and VRAM](raw/n128-pair/hybrid-process.json) · [Full-GPU CSV](raw/n128-pair/full-gpu-gpu-memory.csv) · [Hybrid CSV](raw/n128-pair/hybrid-gpu-memory.csv)

The full-GPU `BinaryAir` interval starts after a synchronization barrier
and runs through the completion barrier. It includes host submission and
allocation, record and applicable reduction-mask uploads, and CUDA trace
generation. The receipt provides this combined wall time and payload sizes.
In the hybrid run the chip samples separately recorded 0.446 s of record
conversion, 9.792 s of CPU trace fill, 1.216 s of transpose, and 0.312 s
for the blocking trace-upload path including allocation and staging. The
barriers used in both runs can change overlap with other work.
[Span instrumentation](../../src/measure/trace_spans.rs) · [Full-GPU samples](raw/n128-pair/full-gpu/timing.json) · [Hybrid samples](raw/n128-pair/hybrid/timing.json)

## Binary rows and payloads

Both executions took 116,020,461 VM instructions across identical segment
instruction counts. The 253,100 binary rows included 27,267 for K × K,
88,968 for E × E, 136,863 for E × K, and one setup row for each field.
The full-GPU receipt contains 112 nonempty chip submissions. The hybrid
receipt records all 555 chip invocations, of which 112 were nonempty.
Per-opcode row totals matched the meter in both runs, and nonempty sample
counts matched the synchronized `BinaryAir` spans in every segment.
[Pair summary](raw/n128-pair/pair.json) · [Full-GPU timing](raw/n128-pair/full-gpu/timing.json) · [Hybrid timing](raw/n128-pair/hybrid/timing.json)

| Binary-field bytes summed across segments | Full-GPU | Hybrid |
| --- | ---: | ---: |
| CPU preflight records | 41,508,400 | 41,508,400 |
| Reduction masks submitted for upload | 13,312 | — |
| Padded trace matrices | 2,028,891,096 | 2,028,891,096 |

The hybrid path uploaded the padded trace matrices. The full-GPU path
submitted 41,521,712 bytes of records and reduction masks and generated
the padded matrices on device. The hybrid binary trace payload was 48.86×
the recorded full-GPU upload payload. These totals cover binary trace data
across the run. The 2 GiB threshold applies to the segmentation model’s
per-segment allocation estimate. [Pair byte totals](raw/n128-pair/pair.json)

## Verification and reproduction

Both timing receipts record CPU verification against the frozen VK,
executable commitment, and expected public values. Both returned
`1e2fdbe9b3d0086a60f9a93157ae78720577bfc127cdf65c3d543bbcdaeb3526`.
The receipts record an identical proof size of 72,440,253 bytes and the
following saved-proof hashes. [Full-GPU receipt](raw/n128-pair/full-gpu/timing.json) · [Hybrid receipt](raw/n128-pair/hybrid/timing.json)

| Backend | Proof SHA-256 |
| --- | --- |
| Full-GPU | `b84c17f11741817f6d8d17464e8268b737c0fc452ced6478c1a376c41fe4c772` |
| Hybrid | `588daf1b4d98c11e190ba9df4f07280cc336beaa3974aae88bfe421c18b83679` |

The separate CUDA validation passed CPU/GPU trace and range-count parity.
Compute Sanitizer memcheck reported zero errors for that test. The example
also verified two full-GPU proofs on CPU while reusing the chip inventory.
[Trace parity](raw/cuda-parity.log) · [Memcheck](raw/cuda-memcheck.log) · [Two-proof example](raw/cuda-proof.log)

The raw evidence archive `full-gpu-raw.tar.gz` had SHA-256
`fb27ca23e2c42b03ee4130a3878dfce7d626c6cec20c5115114c05fbea478d8e`.
All 21 extracted files were checked against the archive. To reproduce
the pair, use the existing frozen `work/source` and `work/binary-app`
artifacts and follow the [bounded-run instructions](../../README.md#validate-one-n128-full-gpu-proof).

The download check verified the proof archive SHA-256 and both proofs’ hashes
and sizes. The full archive is retained at the Git-ignored path
`target/vast-full-gpu/full-gpu-proofs.tar`. The raw receipts and hash evidence
are published with this report. Vast confirmed that the instance was destroyed
and absent from the account’s instance list. The estimated rental was $0.224,
excluding separately billed transfer charges.
[Download receipt](raw/download-receipt.json) · [Lifecycle receipt](raw/lifecycle.json)
