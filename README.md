# OpenVM binary-field extension

This workspace adds native characteristic-two multiplication to the OpenVM v2 CPU interpreter and BabyBear Poseidon2 prover. It supports polynomial-basis fields of degree 64 or 128 and quadratic towers over a configured degree-64 base. The initial backend is CPU-only with interpreted execution. CUDA, GPU proving, AOT, and tail-call dispatch are outside this implementation. Performance has not been benchmarked.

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

Use `GenericSdk<DefaultStarkEngine, BinaryCpuBuilder>` with this configuration. Its transpiler combines the binary-field decoder with RV32IM and OpenVM I/O. The SDK calls `InitFileGenerator` to write `openvm_init.rs`, which the guest includes with `openvm::init!()`. The generated bindings map each canonical descriptor to its index in the configuration. See the [guest](example-guest/src/main.rs) and [SDK proof driver](extension/examples/prove.rs).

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

Formatting, the workspace build, and the all-targets check passed. All eight workspace tests passed, including the SDK example. The tests cover independent bit-serial arithmetic over random and edge operands, dense high-degree tails and nontrivial tower coefficients in the AIR, malformed configuration and instruction encodings, and in-place memory behavior. The mixed-width proof reads an eight-byte base operand ending at the heap boundary while writing an output that partially overlaps the tower input. The adversarial STARK tests reject modified input, product, quotient, output, pointer, and setup witnesses, including a quotient that compensates for a changed product bit modulo BabyBear.

The example compiled the real RV32 guest and confirmed the custom multiply, mixed multiply, and setup opcodes after transpilation. Its unmetered and metered runs agreed. One CPU application proof verified under OpenVM's 100-bit application parameter profile, `app_params_with_100_bits_security(MAX_APP_LOG_STACKED_HEIGHT)`. That profile has upstream circuit and trace-size assumptions. The verification-key reorder and changed executable commitment were rejected.

| Proven operation | Public result in hexadecimal |
| --- | --- |
| 64-bit polynomial multiplication | `48827ab55d976fa0` |
| 128-bit polynomial multiplication | `72d8e4735ff5c975278db1260aa09c20` |
| Quadratic multiplication, constant then linear | `c0bfb9979d9da79e`, `88a0128ff950a65e` |
| Mixed multiplication, constant then linear | `48827ab55d976fa0`, `150f7d66b4aedc81` |

The proof exposes these values as little-endian bytes followed by eight zero bytes, for a total of 64 authenticated bytes.
