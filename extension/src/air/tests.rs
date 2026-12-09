use openvm_circuit::arch::{
    testing::{TestBuilder, TestChipHarness, VmChipTestBuilder},
    Arena, ExecutionError, MatrixRecordArena, MemoryConfig, PreflightExecutor, VmChipWrapper,
    VmStateMut,
};
use openvm_instructions::{instruction::Instruction, VmOpcode};

use super::*;
use crate::{
    execution::BinaryExecutor,
    stark::{p3_field::Field as _, utils::disable_debug_builder},
    BabyBear as F,
};

const LIMIT: u32 = 1 << 12;

fn test_builder() -> VmChipTestBuilder<F> {
    let mut memory = MemoryConfig::default();
    memory.pointer_max_bits = LIMIT.ilog2() as usize;
    memory.timestamp_max_bits = 16;
    memory.decomp = 8;
    memory.addr_spaces[RV32_MEMORY_AS as usize].num_cells = LIMIT as usize;
    VmChipTestBuilder::from_config(memory)
}

fn spec(field: Field, operation: Operation) -> InstructionSpec {
    InstructionSpec {
        opcode: VmOpcode::from_usize(0x1000 + operation as usize),
        field,
        operation,
        limit: LIMIT,
    }
}

fn instruction(spec: InstructionSpec) -> Instruction<F> {
    let [out, lhs, rhs] = if spec.operation == Operation::Setup {
        [0, 8, 0]
    } else {
        [4, 8, 12]
    };
    Instruction::from_usize(spec.opcode, [out, lhs, rhs, 1, 2])
}

fn register(builder: &mut VmChipTestBuilder<F>, offset: usize, ptr: u32) {
    builder.write(1, offset, ptr.to_le_bytes().map(F::from_u8));
}

fn write(builder: &mut VmChipTestBuilder<F>, ptr: usize, bytes: &[u8]) {
    for (i, data) in bytes.chunks_exact(BLOCK).enumerate() {
        let block: [u8; BLOCK] = data.try_into().unwrap();
        builder.write(2, ptr + i * BLOCK, block.map(F::from_u8));
    }
}

fn read(builder: &mut VmChipTestBuilder<F>, ptr: usize, length: usize) -> Vec<u8> {
    (0..length / BLOCK)
        .flat_map(|i| builder.read::<BLOCK>(2, ptr + i * BLOCK))
        .map(|value| value.as_canonical_u32().try_into().unwrap())
        .collect()
}

fn air(builder: &VmChipTestBuilder<F>, spec: InstructionSpec) -> BinaryAir {
    BinaryAir::new(
        spec,
        builder.execution_bridge(),
        builder.memory_bridge(),
        builder.range_checker().bus(),
    )
}

#[test]
fn mixed_operand_ends_at_heap_boundary_and_output_overlaps_left() {
    let mut builder = test_builder();
    let spec = spec(Field::quadratic(0x1b, [1, 2, 1]), Operation::MulBase);
    let air = air(&builder, spec);
    let chip = VmChipWrapper::new(air.filler(builder.range_checker()), builder.memory_helper());
    let mut harness = TestChipHarness::with_capacity(BinaryExecutor(spec), air, chip, 1);
    let lhs = 256;
    let out = lhs + 4;
    let rhs = LIMIT - 8;
    register(&mut builder, 4, out);
    register(&mut builder, 8, lhs);
    register(&mut builder, 12, rhs);
    write(
        &mut builder,
        lhs as usize,
        &0xfedc_ba98_7654_3210_0123_4567_89ab_cdefu128.to_le_bytes(),
    );
    write(
        &mut builder,
        rhs as usize,
        &0xfedc_ba98_7654_3210u64.to_le_bytes(),
    );
    builder.execute(
        &mut harness.executor,
        &mut harness.arena,
        &instruction(spec),
    );
    let expected = 0x150f_7d66_b4ae_dc81_4882_7ab5_5d97_6fa0u128;
    assert_eq!(read(&mut builder, out as usize, 16), expected.to_le_bytes());
    builder
        .build()
        .load(harness)
        .finalize()
        .simple_test()
        .unwrap();
}

fn preflight(
    builder: &mut VmChipTestBuilder<F>,
    spec: InstructionSpec,
) -> Result<(), ExecutionError> {
    let mut pc = 0;
    let width = <BinaryAir as BaseAir<F>>::width(&air(builder, spec));
    let mut arena = MatrixRecordArena::with_capacity(1, width);
    BinaryExecutor(spec).execute(
        VmStateMut::new(
            &mut pc,
            &mut builder.memory.memory,
            &mut builder.streams,
            &mut builder.rng,
            &mut arena,
        ),
        &instruction(spec),
    )
}

#[test]
fn invalid_pointer_ranges_and_setup_mismatch() {
    let field = Field::quadratic(0x1b, [1, 2, 1]);
    for ptr in [LIMIT - 4, LIMIT - 9, LIMIT, u32::MAX - 3] {
        let mut builder = test_builder();
        register(&mut builder, 4, 128);
        register(&mut builder, 8, 256);
        register(&mut builder, 12, ptr);
        assert!(matches!(
            preflight(&mut builder, spec(field, Operation::MulBase)),
            Err(ExecutionError::Fail {
                msg: "binary-field pointer is unaligned or out of bounds",
                ..
            })
        ));
    }
    let mut builder = test_builder();
    let setup = spec(field, Operation::Setup);
    register(&mut builder, 8, LIMIT - 32);
    write(
        &mut builder,
        (LIMIT - 32) as usize,
        &Field::poly128(0x87).descriptor(),
    );
    assert!(matches!(
        preflight(&mut builder, setup),
        Err(ExecutionError::Fail {
            msg: "binary-field setup descriptor mismatch",
            ..
        })
    ));
    write(&mut builder, (LIMIT - 32) as usize, &field.descriptor());
    preflight(&mut builder, setup).unwrap();
}

#[derive(Clone, Copy, Debug)]
enum Mutation {
    InputBit,
    RawProductBit,
    ProductQuotient,
    ReductionQuotient,
    OutputBit,
    Pointer,
    WrappedProductQuotient,
    SetupDescriptor,
}

#[test]
fn verifier_rejects_tampered_rows() {
    // Let the STARK verifier detect bad witnesses through its constraints and interactions.
    disable_debug_builder();
    for mutation in [
        Mutation::InputBit,
        Mutation::RawProductBit,
        Mutation::ProductQuotient,
        Mutation::ReductionQuotient,
        Mutation::OutputBit,
        Mutation::Pointer,
        Mutation::WrappedProductQuotient,
        Mutation::SetupDescriptor,
    ] {
        let mut builder = test_builder();
        let setup = matches!(mutation, Mutation::SetupDescriptor);
        let spec = spec(
            Field::poly64(0x1b),
            if setup {
                Operation::Setup
            } else {
                Operation::Mul
            },
        );
        let air = air(&builder, spec);
        let plan = air.plan.clone();
        let range = builder.range_checker();
        let chip = VmChipWrapper::new(air.filler(range.clone()), builder.memory_helper());
        let mut executor_spec = spec;
        if setup {
            // Generate an otherwise honest row against a different setup descriptor.
            // Only the AIR's configured descriptor differs from the realized memory read.
            executor_spec.field = Field::poly128(0x87);
        }
        let mut harness =
            TestChipHarness::with_capacity(BinaryExecutor(executor_spec), air, chip, 1);
        register(&mut builder, 4, 128);
        register(&mut builder, 8, 256);
        register(&mut builder, 12, 512);
        if setup {
            write(&mut builder, 256, &executor_spec.field.descriptor());
        }
        builder.execute(
            &mut harness.executor,
            &mut harness.arena,
            &instruction(spec),
        );
        let tester = builder.build().load_and_prank_trace(harness, |trace| {
            let (adapter, core) = trace.values.split_at_mut(ADAPTER_WIDTH);
            let cols: &mut AdapterCols<F> = adapter.borrow_mut();
            match mutation {
                Mutation::InputBit => core[plan.lhs.start] = F::ONE,
                Mutation::RawProductBit => core[plan.product_bits.start] = F::ONE,
                Mutation::ProductQuotient => core[plan.product_q.start] = F::ONE,
                Mutation::ReductionQuotient => core[plan.output_q.start] = F::from_u32(256),
                Mutation::OutputBit => core[plan.output_bits.start] = F::ONE,
                Mutation::Pointer => cols.address_bits[LHS][0] = F::ONE,
                Mutation::SetupDescriptor => {}
                Mutation::WrappedProductQuotient => {
                    // x^64 + x^4 + x^3 + x + 1 reduces to zero. Keep the
                    // output and both integer inputs zero while changing the raw witness.
                    let compensation = -F::TWO.inverse();
                    for k in [0, 1, 3, 4, 64] {
                        core[plan.product_bits.start + k] = F::ONE;
                        core[plan.product_q.start + k] = compensation;
                    }
                    for i in [0, 1, 3, 4] {
                        core[plan.output_q.start + i] = F::ONE;
                        // Keep the legal reduction quotient requests balanced.
                        let zero_index = (1 << REDUCTION_Q_BITS) - 1;
                        range.count[zero_index].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                        range.add_count(1, REDUCTION_Q_BITS);
                    }
                }
            }
        });
        assert!(
            tester.finalize().simple_test().is_err(),
            "accepted {mutation:?}"
        );
    }
}

#[test]
fn dense_field_parameters_prove() {
    let cases = [
        (Field::poly64(0xcf58_ee72_0010_891f), 0x61ff_54c0_2d4d_14c1),
        (
            Field::poly128(0xfe5f_9a69_e2ed_353a_964a_28ad_994e_5d47),
            0xfa11_751d_4cb2_1a17_b465_d68b_9f5c_3020,
        ),
        (
            Field::quadratic(0x1b, [0x9016_8a0c_f87e_e269, 0x0123_4567_89ab_cdef, 1]),
            0xd918_e22a_b453_cd25_91d4_1aa6_5a49_43fd,
        ),
    ];
    let mut builder = test_builder();
    let mut harnesses = Vec::new();
    for (index, (field, expected)) in cases.into_iter().enumerate() {
        field.validate().unwrap();
        let spec = InstructionSpec {
            opcode: VmOpcode::from_usize(0x1000 + index * 4),
            ..spec(field, Operation::Mul)
        };
        let air = air(&builder, spec);
        let chip = VmChipWrapper::new(air.filler(builder.range_checker()), builder.memory_helper());
        let mut harness = TestChipHarness::with_capacity(BinaryExecutor(spec), air, chip, 1);
        let lhs = 0xfedc_ba98_7654_3210_0123_4567_89ab_cdefu128;
        let rhs = 0x1234_5678_1234_5678_ffff_ffff_ffff_ffffu128;
        let width = field.bytes();
        register(&mut builder, 4, 128);
        register(&mut builder, 8, 256);
        register(&mut builder, 12, 512);
        write(&mut builder, 256, &lhs.to_le_bytes()[..width]);
        write(&mut builder, 512, &rhs.to_le_bytes()[..width]);
        builder.execute_with_pc(
            &mut harness.executor,
            &mut harness.arena,
            &instruction(spec),
            (index * 4) as u32,
        );
        let expected: u128 = expected;
        assert_eq!(
            read(&mut builder, 128, width),
            expected.to_le_bytes()[..width]
        );
        harnesses.push(harness);
    }
    harnesses
        .into_iter()
        .fold(builder.build(), |tester, harness| tester.load(harness))
        .finalize()
        .simple_test()
        .unwrap();
}
