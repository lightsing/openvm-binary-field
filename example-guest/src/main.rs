#![no_std]
#![no_main]

use openvm_binary_field_guest::{binary_extension_declare, binary_field_declare};

openvm::entry!(main);
openvm::init!();

binary_field_declare! { struct Lean64 { degree: 64, tail: 0x1b } }
binary_field_declare! { struct Poly128 { degree: 128, tail: 0x87 } }
binary_extension_declare! {
    struct Lean128 { base: Lean64, tail: 0x1b, coefficients: [1, 2, 1] }
}

fn reveal(bytes: &[u8], first_word: usize) {
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        openvm::io::reveal_u32(
            u32::from_le_bytes(chunk.try_into().unwrap()),
            first_word + i,
        );
    }
}

fn main() {
    let mut lean64 = Lean64::from_bits(0x0123_4567_89ab_cdef);
    lean64.mul_assign(&Lean64::from_bits(0xfedc_ba98_7654_3210));
    reveal(lean64.as_le_bytes(), 0);

    let poly = Poly128::from_bits(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
    let poly = poly.mul(&Poly128::from_bits(u128::MAX));
    reveal(poly.as_le_bytes(), 2);

    let lhs = Lean128::from_bits(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef);
    let rhs = Lean128::from_bits(0x1234_5678_1234_5678_ffff_ffff_ffff_ffff);
    let quad = lhs.mul(&rhs);
    reveal(quad.as_le_bytes(), 6);

    let mut mixed = lhs;
    mixed.mul_base_assign(&Lean64::from_bits(0xfedc_ba98_7654_3210));
    reveal(mixed.as_le_bytes(), 10);
}
