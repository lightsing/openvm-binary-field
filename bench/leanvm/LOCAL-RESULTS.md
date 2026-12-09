# Local LeanVM validation

The materializer verified 163 frozen source and input files. The native RV32
guest built with `nightly-2026-01-18`. The macOS CPU runner built with Rust
1.96.1 and also passed `cargo check` with `nightly-2026-01-18`. The final
materialization rebuilt the same ELF recorded in the App artifact receipt.

The native guest passed all 41 N1 and 51 N128 preflight cases, including the
native Keccak-f diagnostic, wrong proof and statement cases, and malformed
input cases. Both N128 meter runs used the same frozen aggregate input and
produced the expected public commitment
`1e2fdbe9b3d0086a60f9a93157ae78720577bfc127cdf65c3d543bbcdaeb3526`.

| N128 CPU meter | Frozen aggregate-native | Native Keccak-f and binary multiply |
|---|---:|---:|
| Metered instructions | 550,293,849 | 116,020,461 |
| Metered trace cells | 21,663,454,751 | 5,136,689,965 |
| CPU-metered segments at 2 GiB | 577 | 171 |
| Native Keccak-f instructions | 6,694 | 6,694 |

The change reduces metered instructions by 78.92% and metered trace cells by
76.29%. CPU and GPU segmentation use their respective backend memory models,
so these segment counts are CPU results.

| Executed binary instruction | N128 count |
|---|---:|
| `K * K` | 27,267 |
| `E * E` | 88,968 |
| `E * K` | 136,863 |
| `K` descriptor setup | 1 |
| `E` descriptor setup | 1 |

Squaring and fixed-operand `Scaled` multiplication remain in software. The
counts reflect runtime AIR rows from the actual N128 guest.

The CPU continuation runner also produced and verified a 10-segment App proof
for the native Keccak-f diagnostic using the same binary VM configuration.
The SDK verified the known executable commitment and public output.

The [checksummed receipts](results/local/SHA256SUMS) preserve the local
measurements and the transfer archive hash.

- [N1 preflight](results/local/preflight-n1.json)
- [N128 preflight](results/local/preflight-n128.json)
- [Frozen N128 meter](results/local/baseline-meter-n128.json)
- [Binary N128 meter](results/local/binary-meter-n128.json)
- [Binary preparation](results/local/binary-preparation.json) and [expected executable commitment](results/local/binary-expected-exe.json)
- [Materialized source](results/local/materialized-source.json) and [guest build provenance](results/local/guest-build-provenance.json)
- [Verified CPU continuation proof receipt](results/local/cpu-proof-smoke.json)
- [Binary transfer archive SHA-256 and byte count](results/local/binary-transfer-archive.json)

The standalone runner and matched sampling script record CUDA proofs and
timings when run on the RTX 3090 host.
