use std::mem::{align_of, offset_of, size_of};

use openvm_circuit::system::memory::offline_checker::MemoryBaseAuxCols;
use openvm_circuit_primitives::assert_less_than::LessThanAuxCols;

use super::*;
use crate::BabyBear;

// Column offsets are in field elements and come from the Rust AIR layout. The kernel
// handles the common layout of a timestamp column followed by two decomposition limbs.
const _: () = {
    assert!(size_of::<BabyBear>() == size_of::<u32>());
    assert!(align_of::<BabyBear>() == align_of::<u32>());
    assert!(offset_of!(MemoryBaseAuxCols<u8>, prev_timestamp) == 0);
    assert!(offset_of!(MemoryBaseAuxCols<u8>, timestamp_lt_aux) == 1);
    assert!(offset_of!(LessThanAuxCols<u8, 2>, lower_decomp) == 0);
    assert!(size_of::<MemoryReadAuxCols<u8>>() == 3);
    assert!(offset_of!(MemoryWriteAuxCols<u8, BLOCK>, base) == 0);
    assert!(offset_of!(MemoryWriteAuxCols<u8, BLOCK>, prev_data) == 3);
    assert!(size_of::<MemoryWriteAuxCols<u8, BLOCK>>() == 7);
    assert!(REGISTER_BITS == 5 && POINTER_BITS == 29 && BLOCK == 4);
    assert!(OUTPUT == 0 && LHS == 1 && RHS == 2);
    assert!(MAX_READS == 8 && MAX_WRITES == 4);
};

#[repr(C)]
pub(crate) struct GpuColumnOffsets {
    active: u32,
    pc: u32,
    timestamp: u32,
    reg_index: u32,
    address_bits: u32,
    slack_bits: u32,
    reg_aux: u32,
    read_aux: u32,
    write_aux: u32,
    lhs: u32,
    rhs: u32,
    product_bits: u32,
    product_q: u32,
    output_bits: u32,
    output_q: u32,
}

#[repr(C)]
pub(crate) struct GpuPlan {
    columns: GpuColumnOffsets,
    sizes: [u32; 3],
    limit: u32,
    timestamp_bits: u32,
    range_bits: u32,
    product_degree: u32,
    product_inputs: [[u32; 2]; 4],
    product_count: u32,
    output_len: u32,
    product_q_bits: u32,
    reduction_q_bits: u32,
}

const _: () = {
    assert!(size_of::<GpuColumnOffsets>() == 60);
    assert!(align_of::<GpuPlan>() == 4 && size_of::<GpuPlan>() == 136);
    assert!(offset_of!(GpuPlan, columns) == 0);
    assert!(offset_of!(GpuPlan, sizes) == 60);
    assert!(offset_of!(GpuPlan, limit) == 72);
    assert!(offset_of!(GpuPlan, timestamp_bits) == 76);
    assert!(offset_of!(GpuPlan, range_bits) == 80);
    assert!(offset_of!(GpuPlan, product_degree) == 84);
    assert!(offset_of!(GpuPlan, product_inputs) == 88);
    assert!(offset_of!(GpuPlan, product_count) == 120);
    assert!(offset_of!(GpuPlan, output_len) == 124);
    assert!(offset_of!(GpuPlan, product_q_bits) == 128);
    assert!(offset_of!(GpuPlan, reduction_q_bits) == 132);
};

// The record is uploaded directly from DenseRecordArena. The device interprets the byte
// inputs as little-endian u32s so even the first word of each operand is naturally aligned.
const _: () = {
    assert!(cfg!(target_endian = "little"));
    assert!(align_of::<Record>() == 4 && size_of::<Record>() == 164);
    assert!(offset_of!(Record, pc) == 0);
    assert!(offset_of!(Record, timestamp) == 4);
    assert!(offset_of!(Record, registers) == 8);
    assert!(offset_of!(Record, addresses) == 12);
    assert!(offset_of!(Record, reg_prev) == 24);
    assert!(offset_of!(Record, read_prev) == 36);
    assert!(offset_of!(Record, write_prev) == 68);
    assert!(offset_of!(Record, prev_data) == 84);
    assert!(offset_of!(Record, inputs) == 100);
    assert!(openvm_binary_field_model::DESCRIPTOR_BYTES == 32);
};

impl BinaryAir {
    pub(crate) fn gpu_spec(&self) -> InstructionSpec {
        self.spec
    }

    pub(crate) fn gpu_plan(&self, timestamp_bits: usize, range_count_len: usize) -> GpuPlan {
        let plan = &self.plan;
        let range_bits = self.range.range_max_bits;
        assert!(range_bits >= REDUCTION_Q_BITS);
        assert_eq!(range_count_len, 1 << (range_bits + 1));
        assert!(timestamp_bits <= 29 && timestamp_bits <= 2 * range_bits);
        let mut product_inputs = [[0; 2]; 4];
        let product_degree = plan.products.first().map_or(0, |product| product.degree);
        for (dst, product) in product_inputs.iter_mut().zip(&plan.products) {
            assert_eq!(product.degree, product_degree);
            assert_eq!(product.lhs_offset % 64, 0);
            assert_eq!(product.rhs_offset % 64, 0);
            *dst = [
                (product.lhs_offset / 64) as u32,
                (product.rhs_offset / 64) as u32,
            ];
        }
        assert!(matches!(
            (product_degree, plan.products.len()),
            (0, 0) | (64, 1 | 2 | 4) | (128, 1)
        ));

        let core_column = |range: &Range<usize>| (ADAPTER_WIDTH + range.start) as u32;
        let from = offset_of!(AdapterCols<u8>, from);
        GpuPlan {
            columns: GpuColumnOffsets {
                active: offset_of!(AdapterCols<u8>, active) as u32,
                pc: (from + offset_of!(ExecutionState<u8>, pc)) as u32,
                timestamp: (from + offset_of!(ExecutionState<u8>, timestamp)) as u32,
                reg_index: offset_of!(AdapterCols<u8>, reg_index) as u32,
                address_bits: offset_of!(AdapterCols<u8>, address_bits) as u32,
                slack_bits: offset_of!(AdapterCols<u8>, slack_bits) as u32,
                reg_aux: offset_of!(AdapterCols<u8>, reg_aux) as u32,
                read_aux: offset_of!(AdapterCols<u8>, read_aux) as u32,
                write_aux: offset_of!(AdapterCols<u8>, write_aux) as u32,
                lhs: core_column(&plan.lhs),
                rhs: core_column(&plan.rhs),
                product_bits: core_column(&plan.product_bits),
                product_q: core_column(&plan.product_q),
                output_bits: core_column(&plan.output_bits),
                output_q: core_column(&plan.output_q),
            },
            sizes: self.spec.sizes().map(|size| size as u32),
            limit: self.spec.limit,
            timestamp_bits: timestamp_bits as u32,
            range_bits: range_bits as u32,
            product_degree: product_degree as u32,
            product_inputs,
            product_count: plan.products.len() as u32,
            output_len: plan.output_bits.len() as u32,
            product_q_bits: PRODUCT_Q_BITS as u32,
            reduction_q_bits: REDUCTION_Q_BITS as u32,
        }
    }

    pub(crate) fn gpu_reduction_masks(&self) -> Vec<u64> {
        let plan = &self.plan;
        let Some(product) = plan.products.first() else {
            return Vec::new();
        };
        let raw_len = 2 * product.degree - 1;
        // Each product starts on a word boundary on the device, with one unused bit
        // after its last coefficient. The AIR numbers the coefficients without gaps.
        let words_per_output = (raw_len + 1) * plan.products.len() / 64;
        let mut masks = vec![0; plan.reduction.len() * words_per_output];
        for (output, terms) in plan.reduction.iter().enumerate() {
            let start = output * words_per_output;
            for &index in terms {
                let packed_index = index + index / raw_len;
                masks[start + packed_index / 64] |= 1 << (packed_index % 64);
            }
        }
        masks
    }
}
