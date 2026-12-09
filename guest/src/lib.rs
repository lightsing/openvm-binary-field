#![no_std]

extern crate self as openvm_binary_field_guest;

pub use openvm_binary_field_macros::{
    binary_extension_declare, binary_field_declare, binary_field_init,
};
pub use openvm_binary_field_model::{Field, DESCRIPTOR_BYTES};

#[cfg(target_os = "zkvm")]
use openvm_binary_field_model::{Operation, CUSTOM_FUNCT3, CUSTOM_OPCODE};

/// # Safety
///
/// The descriptor pointer must be readable for 32 bytes and 4-byte aligned.
#[cfg(target_os = "zkvm")]
#[doc(hidden)]
#[inline(always)]
pub unsafe fn __setup<const INDEX: usize>(descriptor: *const u8) {
    // SAFETY: the caller provides a valid descriptor. The opcode leaves the registers intact.
    unsafe {
        core::arch::asm!(
            ".insn r {opcode}, {funct3}, {funct7}, x0, {descriptor}, x0",
            opcode = const CUSTOM_OPCODE,
            funct3 = const CUSTOM_FUNCT3,
            funct7 = const Operation::Setup.function(INDEX),
            descriptor = in(reg) descriptor,
            options(nostack),
        )
    };
}

/// # Safety
///
/// All pointers must be 4-byte aligned and valid for their operand widths.
/// Output may overlap either input.
#[cfg(target_os = "zkvm")]
#[doc(hidden)]
#[inline(always)]
pub unsafe fn __multiply<const INDEX: usize, const MIXED: bool>(
    output: *mut u8,
    lhs: *const u8,
    rhs: *const u8,
) {
    // SAFETY: the caller provides valid operands. The destination register holds a pointer.
    unsafe {
        core::arch::asm!(
            ".insn r {opcode}, {funct3}, {funct7}, {output}, {lhs}, {rhs}",
            opcode = const CUSTOM_OPCODE,
            funct3 = const CUSTOM_FUNCT3,
            funct7 = const (if MIXED { Operation::MulBase } else { Operation::Mul }).function(INDEX),
            output = in(reg) output,
            lhs = in(reg) lhs,
            rhs = in(reg) rhs,
            options(nostack),
        )
    };
}

/// A degree-64 base field accepted by quadratic guest operations.
///
/// # Safety
///
/// `aligned_le_bytes` must return a 4-byte-aligned reference to the eight canonical
/// little-endian polynomial-basis bytes. `TAIL` must describe that base field's modulus.
pub unsafe trait BinaryField64 {
    const TAIL: u64;

    fn aligned_le_bytes(&self) -> &[u8; 8];
}
