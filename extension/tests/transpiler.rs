use openvm_binary_field::{BinaryVmConfig, Field};
use openvm_circuit::openvm_stark_sdk::openvm_stark_backend::p3_field::PrimeField32;
use openvm_sdk_config::TranspilerConfig;

fn encode(function: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    function << 25 | rs2 << 20 | rs1 << 15 | 4 << 12 | rd << 7 | 0x2b
}

#[test]
fn supported_vm_opcodes_and_strict_decoding() {
    let config =
        BinaryVmConfig::new(vec![Field::poly64(0x1b), Field::quadratic(0x1b, [1, 2, 1])]).unwrap();
    let transpiler = config.transpiler();
    let decoded = transpiler.transpile(&[encode(6, 3, 4, 5)]).unwrap();
    let instruction = decoded[0].as_ref().unwrap();
    assert_eq!(instruction.opcode.as_usize(), 0x1006);
    assert_eq!(instruction.a.as_canonical_u32(), 12);
    assert_eq!(instruction.b.as_canonical_u32(), 16);
    assert_eq!(instruction.c.as_canonical_u32(), 20);

    assert!(transpiler.transpile(&[encode(1, 0, 4, 0)]).is_ok());
    for word in [
        encode(1, 3, 4, 0),
        encode(1, 0, 4, 1),
        encode(2, 3, 4, 5),   // Mixed multiplication on a polynomial field.
        encode(3, 3, 4, 5),   // Reserved operation.
        encode(8, 3, 4, 5),   // First unconfigured index.
        encode(124, 3, 4, 5), // Highest encodable index.
        encode(127, 3, 4, 5),
    ] {
        assert!(
            transpiler.transpile(&[word]).is_err(),
            "accepted {word:#010x}"
        );
    }
}
