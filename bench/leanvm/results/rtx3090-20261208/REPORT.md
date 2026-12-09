# LeanVM N128 binary-field proving on an RTX 3090

Over three N128 pairs, median App proving wall fell from **213.342 s** to **69.916 s**, a **3.05×** speedup and **67.2%** reduction. Every measured proof and both warmups passed verification against the known App key, executable commitment, and expected public values.

Adding same-host inner generation and serialization gives **70.841 s** for serial aggregate proving, **2.54×** the **27.837 s** direct leanSPHINCS control.

All fresh outer runs used one host with an NVIDIA GeForce RTX 3090, an AMD Ryzen 9 5950X 16-Core Processor, and NVIDIA driver `595.91.07`. The container image was `nvidia/cuda:12.9.1-devel-ubuntu24.04`. The CUDA host runner was built with Rust `nightly-2026-01-18`. Both arms used the same runner, six threads, a 2 GiB segmentation threshold, and 100-bit App parameters. OpenVM was pinned to `15a7ab6baed03d75050dbef2bbad4b4e98fb8dba`. [CUDA container](raw/cuda-container.json) · [Hardware and environment](raw/gpu-n128/environment.json) · [Runner source receipt](raw/gpu-n128/sources.json)

The N128 workload authenticates 128 distinct, already-signed 32-byte prehashed messages using eight rotating `TESTONLY` keys per signature scheme. The ECDSA control recovers the signer through Alloy and compares the recovered address with the expected sender. Both aggregate variants use the same frozen N128 proof input and native Keccak-f path. The binary guest uses native K × K, E × E, and E × K. Squaring and fixed-operand Scaled multiplication run in software.

## Fresh outer measurements

Each aggregate column gives the median [min–max] across three alternating pairs. Direct leanSPHINCS and ECDSA each have one measured control on the original executable. The N1 warmups are listed in the run receipts and excluded from these summaries.

The local CPU meter counted 21,663,454,751 trace cells for the frozen aggregate and 5,136,689,965 for the binary guest, a 76.29% reduction. Those counts follow the CPU cost model. GPU traces use their own padding and segment layout. [CPU metering and correctness results](../../LOCAL-RESULTS.md)

| Metric | Frozen aggregate | Binary aggregate | Direct leanSPHINCS | ECDSA |
| --- | ---: | ---: | ---: | ---: |
| App proving wall, s | 213.342 [213.259–213.624] | 69.916 [69.729–70.038] | 27.837 | 4.107 |
| Process wall including verification and save, s | 228.468 [228.160–228.509] | 75.981 [75.903–76.132] | 31.431 | 5.530 |
| CPU verification and binding, s | 13.009 [12.945–13.310] | 4.338 [4.333–4.421] | 2.290 | 0.204 |
| Segments | 381 [381–381] | 111 [111–111] | 51 | 4 |
| Executed VM instructions | 550,293,849 [550,293,849–550,293,849] | 116,020,461 [116,020,461–116,020,461] | 29,453,231 | 3,386,060 |
| App proof, bytes | 236,709,698 [236,709,698–236,709,698] | 72,440,253 [72,440,253–72,440,253] | 37,200,544 | 2,956,851 |
| Peak sampled VRAM, MiB | 5,208 [5,208–5,208] | 5,204 [5,204–5,204] | 5,208 | 5,136 |
| Peak process RSS, MiB | 1,328.7 [1,327.5–1,329.1] | 878.1 [875.9–878.1] | 556.8 | 590.2 |
| Process user CPU, s | 216.924 [216.702–217.055] | 92.650 [92.329–92.808] | 30.142 | 10.294 |
| Process system CPU, s | 13.153 [13.131–13.224] | 3.453 [3.379–3.480] | 1.447 | 0.935 |

The median within-pair App proving speedup was 3.05× [3.05–3.06×]. App proving wall covers VM reset, execution metering, all continuation segment processing, and construction of the final public-values Merkle proof. Process wall also includes artifact loading, setup, CPU verification and binding, and saving the proof. VRAM is the whole-card peak sampled at 1 s intervals. CUDA activity can peak between samples.

## App proving phases

Times below are seconds. Each metric is summed within a run before computing median and range. Summing the independently computed medians of disjoint App proving phases can differ from the median App proving wall. Artifact loading, prover setup, verification, and proof saving have separate process timings. The largest median phase savings were in **Synchronized GPU STARK proving** (80.119 s) and **Initial memory transfer + Merkle tree construction** (47.766 s).

| Phase | Frozen aggregate | Binary aggregate | Direct leanSPHINCS | ECDSA |
| --- | ---: | ---: | ---: | ---: |
| VM reset | 0.025 [0.023–0.025] | 0.022 [0.022–0.024] | 0.024 | 0.024 |
| Whole-guest metering | 3.636 [3.593–3.658] | 0.790 [0.781–0.806] | 0.332 | 0.244 |
| Initial memory transfer + Merkle tree construction | 67.457 [67.435–67.508] | 19.692 [19.672–19.700] | 9.123 | 0.872 |
| CPU segment preflight | 20.838 [20.810–20.856] | 8.633 [8.554–8.679] | 1.301 | 0.249 |
| Full trace generation | 6.640 [6.617–6.962] | 6.168 [6.114–6.226] | 0.496 | 1.338 |
| Remaining trace generation | 6.640 [6.617–6.962] | 1.610 [1.599–1.667] | 0.496 | 1.338 |
| Synchronized GPU STARK proving | 114.721 [114.656–114.733] | 34.603 [34.582–34.608] | 16.550 | 1.367 |
| Final public-values Merkle proof | 0.000035 [0.000035–0.000035] | 0.000036 [0.000035–0.000036] | 0.000035 | 0.000035 |
| Other App proving wall | 0.012 [0.000903–0.018] | 0.002 [0.002–0.002] | 0.013 | 0.013 |
| Artifact and input load | 0.557 [0.537–0.569] | 0.690 [0.679–0.703] | 0.521 | 0.539 |
| Prover setup | 0.278 [0.275–0.278] | 0.353 [0.352–0.357] | 0.270 | 0.279 |
| CPU verification and binding | 13.009 [12.945–13.310] | 4.338 [4.333–4.421] | 2.290 | 0.204 |
| Proof save and hash | 0.527 [0.520–0.538] | 0.129 [0.126–0.130] | 0.092 | 0.004 |

The raw key `initial_memory_upload_ns` charges both initial memory transfer and GPU Merkle tree construction. The barrier waits for both operations. [Pinned OpenVM source](https://github.com/openvm-org/openvm/blob/15a7ab6baed03d75050dbef2bbad4b4e98fb8dba/crates/vm/src/system/cuda/memory.rs#L77-L108)

Synchronized GPU STARK proving is the host wall interval for `engine.prove` and its completion barrier. Initial-memory Merkle work and other trace generation have separate intervals. Remaining trace generation subtracts the synchronized binary-chip spans from full trace generation and includes other chips, framework overhead, and synchronization. In each run, full trace generation is the sum of remaining trace generation and binary-chip elapsed intervals. The binary subtimings below are inside those intervals.

The median segment count fell from 381 to 111. The median run-level mean STARK time per segment was 0.301 s on the frozen aggregate and 0.312 s on the binary aggregate. The equivalent initialization means were 0.177 s and 0.177 s per segment.

| Binary chip timing | Binary aggregate, s |
| --- | ---: |
| Binary-chip elapsed intervals | 4.558 [4.515–4.560] |
| Binary record conversion | 0.241 [0.240–0.247] |
| Binary CPU trace fill | 3.517 [3.470–3.520] |
| Binary row-to-column transpose | 0.450 [0.448–0.452] |
| Binary pre-upload stream wait | 0.000506 [0.000498–0.000559] |
| Binary completed host-to-device upload | 0.211 [0.210–0.213] |
| Conversion + CPU fill + transpose + completed H2D | 4.418 [4.377–4.426] |

Completed H2D includes allocation, staging, and waiting for completion on the shared stream. It measures the binary trace upload path separately from initial VM memory transfer. The named binary substeps are scope measurements inside the elapsed binary-chip intervals.

## Same-host inner generation and serial sequencer cost

The native host generated and verified the same frozen 289,600-byte LeanVM inner proof with 125-bit parameters using six threads. One warmup preceded five measured samples. [Native host receipts](raw/native-n128/host.json)

| Native inner stage | Seconds |
| --- | ---: |
| Aggregate proof generation | 0.924180 [0.916102–0.928526] |
| Proof serialization | 0.000030 [0.000025–0.000035] |
| Generation + serialization per sample | 0.924210 [0.916132–0.928561] |
| Native verification | 0.015382 [0.015304–0.021462] |
| Cold setup, one observation | 0.803372 |

The serial model adds the median inner generation and serialization sum to the median outer App proving wall. Direct leanSPHINCS and ECDSA prove without a LeanVM inner proof. Cold setup, native verification, outer setup and verification, and proof saving are outside this serial model.

| Fresh N128 path | Inner, s | Outer, s | Serial total, s | Relative to direct |
| --- | ---: | ---: | ---: | ---: |
| Frozen aggregate | 0.924 | 213.342 | 214.266 | 7.70× |
| Binary aggregate | 0.924 | 69.916 | 70.841 | 2.54× |
| Direct leanSPHINCS | 0.000 | 27.837 | 27.837 | 1.00× |
| ECDSA | 0.000 | 4.107 | 4.107 | 0.15× |

## Historical RTX 3090 context

On the earlier Xeon host, original App proving took 208 s for native-Keccak-f aggregate, 29 s for direct leanSPHINCS, and 5.69 s for ECDSA. These are single historical internal App timings from a different host and runner. The speedup above uses only the fresh matched pairs. The historical CLI wall timed proving and proof output with verification separate. [Historical measurements](raw/historical-rtx3090-measurements.json)

## Verification and run receipts

The analysis matched each receipt against its pre-frozen executable commitment and key hashes, the original input digest and public output, and the common runner hash. The aggregate and direct cases returned `1e2fdbe9b3d0086a60f9a93157ae78720577bfc127cdf65c3d543bbcdaeb3526`. The ECDSA control matched its own frozen output. The analysis checked per-segment phase accounting and binary rows. The timing receipts record SDK proof verification and carry the saved proof size and SHA-256 for all runs. [Analysis data](analysis.json)

A post-run host check rehashed all 10 outer proofs and 29 measured source files. All 6 freshly generated inner inputs matched the decoded frozen N128 input. [Remote verification receipt](raw/remote-verification.json)

The separate archive contains the full proofs and input archives. The local archive path is a workspace artifact under the ignored `target/` directory. [Archive size and SHA-256 receipt](archive-receipt.json) · [Local results archive](../../../../target/vast-hybrid/openvm-binary-field-rtx3090-n128-20261208.tar.gz)

The local download check rehashed all 10 outer proofs, verified 6 fresh inner proof and input bindings, and matched 29 measured source files. [Local download verification](download-verified.json)

Vast confirmed instance `64878948` absent at `2026-12-09T06:25:42.152670+00:00` after teardown. The account had no remaining instances at that check. [Rental cleanup receipt](cleanup.json)

## Rental cost

Observed account credit decreased by **$0.229762** between the pre-rental and post-cleanup readings. The final invoice was pending.

The elapsed-rate estimate was **$0.293434** across all 3 rentals, including two unsuccessful startup attempts and the **$0.208315** estimate for the successful rental. The estimate uses elapsed time and hourly quotes including disk, before transfer charges or billing adjustments. [Cost and estimate receipt](cost.json)

## Per-run receipts and backend logs

- warmup-baseline · [Timing and proof](raw/gpu-n128/warmup-baseline/timing.json) · [Process and GPU memory](raw/gpu-n128/warmup-baseline-process.json)
- warmup-binary · [Timing and proof](raw/gpu-n128/warmup-binary/timing.json) · [Process and GPU memory](raw/gpu-n128/warmup-binary-process.json)
- n128-baseline-1 · [Timing and proof](raw/gpu-n128/n128-baseline-1/timing.json) · [Process and GPU memory](raw/gpu-n128/n128-baseline-1-process.json)
- n128-binary-1 · [Timing and proof](raw/gpu-n128/n128-binary-1/timing.json) · [Process and GPU memory](raw/gpu-n128/n128-binary-1-process.json)
- n128-binary-2 · [Timing and proof](raw/gpu-n128/n128-binary-2/timing.json) · [Process and GPU memory](raw/gpu-n128/n128-binary-2-process.json)
- n128-baseline-2 · [Timing and proof](raw/gpu-n128/n128-baseline-2/timing.json) · [Process and GPU memory](raw/gpu-n128/n128-baseline-2-process.json)
- n128-baseline-3 · [Timing and proof](raw/gpu-n128/n128-baseline-3/timing.json) · [Process and GPU memory](raw/gpu-n128/n128-baseline-3-process.json)
- n128-binary-3 · [Timing and proof](raw/gpu-n128/n128-binary-3/timing.json) · [Process and GPU memory](raw/gpu-n128/n128-binary-3-process.json)
- n128-baseline-direct · [Timing and proof](raw/gpu-n128/n128-baseline-direct/timing.json) · [Process and GPU memory](raw/gpu-n128/n128-baseline-direct-process.json)
- n128-baseline-ecdsa · [Timing and proof](raw/gpu-n128/n128-baseline-ecdsa/timing.json) · [Process and GPU memory](raw/gpu-n128/n128-baseline-ecdsa-process.json)
- [cuda-dense-test.log](raw/cuda-dense-test.log)
- [cuda-proof-smoke.log](raw/cuda-proof-smoke.log)
