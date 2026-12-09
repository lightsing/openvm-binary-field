use std::sync::atomic::Ordering;

use openvm_circuit::{
    arch::DenseRecordArena,
    openvm_cuda_backend::{data_transporter::transport_matrix_d2h_row_major, GpuBackend},
};
use openvm_circuit_primitives::{
    var_range::{VariableRangeCheckerChip, VariableRangeCheckerChipGPU, NUM_VARIABLE_RANGE_COLS},
    Chip,
};
use openvm_cuda_common::{
    copy::{cuda_memcpy_on, MemCopyD2H},
    stream::GpuDeviceCtx,
};

use super::*;
use crate::{
    gpu::BinaryGpuChip, records::dense_to_matrix, reset_gpu_metrics, snapshot_gpu_metrics,
    stark::prover::MatrixDimensions, BabyBearPoseidon2Config, CpuBackend,
};

const CPU_SENTINEL_BIN: usize = (1 << 3) + 5 - 1;
const CPU_SENTINEL_COUNT: u32 = 11;

fn gpu_counts(range: &VariableRangeCheckerChipGPU) -> Vec<u32> {
    let mut counts = vec![0u32; range.count.len()];
    // The checker stores raw integer counts and encodes them when it generates its trace.
    unsafe {
        cuda_memcpy_on::<true, false>(
            counts.as_mut_ptr().cast(),
            range.count.as_ptr().cast(),
            size_of_val(counts.as_slice()),
            &range.device_ctx,
        )
        .unwrap();
    }
    range.device_ctx.stream.to_host_sync().unwrap();
    counts
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn dense_records(
    builder: &mut VmChipTestBuilder<F>,
    spec: InstructionSpec,
    rows: usize,
    timestamp_bits: usize,
) -> DenseRecordArena {
    let [out_size, lhs_size, rhs_size] = spec.sizes();
    let [out_size, lhs_size, rhs_size] = [out_size as u32, lhs_size as u32, rhs_size as u32];
    let mut arena = DenseRecordArena::with_byte_capacity(rows * size_of::<Record>());
    let mut executor = BinaryExecutor(spec);
    let mut random = 0x128_675e_64d2_1fbd;
    builder.memory.memory.timestamp = 1 << (timestamp_bits - 2);
    for i in 0..rows {
        if i == rows - 1 {
            builder.memory.memory.timestamp = (1 << timestamp_bits) - 64;
        }
        if spec.operation == Operation::Setup {
            let lhs = if i % 2 == 0 { 0 } else { spec.limit - lhs_size };
            register(builder, 124, lhs);
            write(builder, lhs as usize, &spec.field.descriptor());
        } else {
            let (lhs, rhs, out) = match i % 5 {
                0 => (0, spec.limit - rhs_size, 0),
                1 => (256, spec.limit - rhs_size, 260),
                2 => (256, 260, 256),
                3 => (256, 512, spec.limit - out_size),
                _ => (spec.limit - lhs_size, 0, 0),
            };
            for (reg, pointer) in [(4, out), (124, lhs), (12, rhs)] {
                register(builder, reg, pointer);
            }
            let low_top_bit = 1 << (lhs_size * 8 - 1);
            let high_top_bit = 1 << (rhs_size * 8 - 1);
            let (a, b) = match i {
                0 => (u128::MAX, u128::MAX),
                1 => (0, u128::MAX),
                2 => (1, 1),
                3 => (low_top_bit, high_top_bit),
                _ => (
                    u128::from(next_random(&mut random))
                        | (u128::from(next_random(&mut random)) << 64),
                    u128::from(next_random(&mut random))
                        | (u128::from(next_random(&mut random)) << 64),
                ),
            };
            write(builder, lhs as usize, &a.to_le_bytes()[..lhs_size as usize]);
            write(builder, rhs as usize, &b.to_le_bytes()[..rhs_size as usize]);
        }
        let registers = if spec.operation == Operation::Setup {
            [0, 124, 0, 1, 2]
        } else {
            [4, 124, 12, 1, 2]
        };
        let instruction = Instruction::from_usize(spec.opcode, registers);
        builder.execute_with_pc(
            &mut executor,
            &mut arena,
            &instruction,
            0x1fff_f000 + 4 * i as u32,
        );
    }
    arena
}

#[test]
fn full_gpu_traces_match_cpu_and_reset_range_counts() {
    reset_gpu_metrics();
    let device = GpuDeviceCtx::for_current_device().unwrap();
    let fields = [
        Field::poly64(0x1b),
        Field::poly64(0xcf58_ee72_0010_891f),
        Field::poly128(0x87),
        Field::poly128(0xfe5f_9a69_e2ed_353a_964a_28ad_994e_5d47),
        Field::quadratic(0x1b, [1, 2, 1]),
        Field::quadratic(
            0xcf58_ee72_0010_891f,
            [0x9016_8a0c_f87e_e269, 0x0123_4567_89ab_cdef, 1],
        ),
    ];
    for (field_index, field) in fields.into_iter().enumerate() {
        field.validate().unwrap();
        let mut config = MemoryConfig::default();
        if field_index != fields.len() - 1 {
            config.pointer_max_bits = LIMIT.ilog2() as usize;
            config.timestamp_max_bits = 16;
            config.decomp = 8;
            config.addr_spaces[RV32_MEMORY_AS as usize].num_cells = LIMIT as usize;
        }
        let limit = config.addr_spaces[RV32_MEMORY_AS as usize].num_cells as u32;
        let timestamp_bits = config.timestamp_max_bits;

        for operation in [Operation::Setup, Operation::Mul, Operation::MulBase] {
            if operation == Operation::MulBase && !field.is_quadratic() {
                continue;
            }
            let spec = InstructionSpec {
                opcode: VmOpcode::from_usize(0x1000 + 4 * field_index + operation as usize),
                limit,
                ..spec(field, operation)
            };
            let builder = VmChipTestBuilder::<F>::from_config(config.clone());
            let air = air(&builder, spec);
            let width = <BinaryAir as BaseAir<F>>::width(&air);
            let bus = builder.range_checker().bus();
            let shared_cpu =
                (field_index % 2 == 0).then(|| Arc::new(VariableRangeCheckerChip::new(bus)));
            let gpu_range = Arc::new(match &shared_cpu {
                Some(cpu) => VariableRangeCheckerChipGPU::hybrid(cpu.clone(), device.clone()),
                None => VariableRangeCheckerChipGPU::new(bus, device.clone()),
            });
            let gpu_chip = BinaryGpuChip::new(&air, gpu_range.clone(), timestamp_bits, 0);

            let first_sample = snapshot_gpu_metrics().len();
            let row_counts = [0, 1, 31, 32, 33, 137, 0, 33];
            for (segment, rows) in row_counts.into_iter().enumerate() {
                let case = (field, operation, segment, rows);
                let mut builder = VmChipTestBuilder::<F>::from_config(config.clone());
                let dense = dense_records(&mut builder, spec, rows, timestamp_bits);
                let cpu_range = builder.range_checker();
                cpu_range.clear();

                if let Some(cpu) = &shared_cpu {
                    cpu.count[CPU_SENTINEL_BIN].store(CPU_SENTINEL_COUNT, Ordering::Relaxed);
                }
                let sample_count = snapshot_gpu_metrics().len();
                if rows == 0 {
                    let empty = gpu_chip.generate_proving_ctx(dense);
                    assert_eq!(
                        (empty.common_main.height(), empty.common_main.width()),
                        (0, 0)
                    );
                    assert!(empty.common_main.buffer().as_ptr().is_null());
                    assert_eq!(snapshot_gpu_metrics().len(), sample_count);
                    assert!(gpu_counts(&gpu_range).iter().all(|&count| count == 0));
                } else {
                    let mut cpu_arena =
                        DenseRecordArena::with_byte_capacity(dense.allocated().len());
                    cpu_arena
                        .alloc_bytes(dense.allocated().len())
                        .copy_from_slice(dense.allocated());
                    let cpu_chip =
                        VmChipWrapper::new(air.filler(cpu_range.clone()), builder.memory_helper());
                    let expected =
                        Chip::<_, CpuBackend<BabyBearPoseidon2Config>>::generate_proving_ctx(
                            &cpu_chip,
                            dense_to_matrix(cpu_arena, width),
                        );
                    let actual = gpu_chip.generate_proving_ctx(dense);
                    assert_eq!(
                        actual.common_main.height(),
                        rows.next_power_of_two(),
                        "{case:?}"
                    );
                    assert_eq!(actual.common_main.width(), width, "{case:?}");
                    let actual =
                        transport_matrix_d2h_row_major(&actual.common_main, &device).unwrap();
                    for (i, (actual, expected)) in actual
                        .values
                        .iter()
                        .zip(&expected.common_main.values)
                        .enumerate()
                    {
                        assert_eq!(
                            actual,
                            expected,
                            "{case:?} row {} column {}",
                            i / width,
                            i % width
                        );
                    }
                    assert_eq!(
                        actual.values.len(),
                        expected.common_main.values.len(),
                        "{case:?}"
                    );
                }
                let expected = cpu_range
                    .count
                    .iter()
                    .map(|value| value.load(Ordering::Relaxed))
                    .collect::<Vec<_>>();
                assert_eq!(gpu_counts(&gpu_range), expected, "GPU counts {case:?}");
                if let Some(cpu) = &shared_cpu {
                    assert!(
                        cpu.count.iter().enumerate().all(|(bin, count)| {
                            count.load(Ordering::Relaxed)
                                == if bin == CPU_SENTINEL_BIN {
                                    CPU_SENTINEL_COUNT
                                } else {
                                    0
                                }
                        }),
                        "CPU counts changed while generating binary trace {case:?}"
                    );
                }

                let range_trace =
                    Chip::<(), GpuBackend>::generate_proving_ctx(gpu_range.as_ref(), ());
                let range_values = range_trace.common_main.to_host_on(&device).unwrap();
                let mult_col = &range_values[(NUM_VARIABLE_RANGE_COLS - 1) * expected.len()..];
                for (bin, (&actual, expected)) in mult_col.iter().zip(expected).enumerate() {
                    let cpu = if shared_cpu.is_some() && bin == CPU_SENTINEL_BIN {
                        CPU_SENTINEL_COUNT
                    } else {
                        0
                    };
                    assert_eq!(
                        actual.as_canonical_u32(),
                        expected + cpu,
                        "range trace {case:?} bin {bin}"
                    );
                }
                assert!(
                    gpu_counts(&gpu_range).iter().all(|&count| count == 0),
                    "GPU counts were not cleared {case:?}"
                );
                if let Some(cpu) = &shared_cpu {
                    assert!(cpu
                        .count
                        .iter()
                        .all(|count| count.load(Ordering::Relaxed) == 0));
                }
            }

            let samples = snapshot_gpu_metrics();
            let samples = &samples[first_sample..];
            let occupied: Vec<_> = row_counts
                .into_iter()
                .enumerate()
                .filter(|&(_, rows)| rows != 0)
                .collect();
            assert_eq!(samples.len(), occupied.len());
            for (sample, (segment, rows)) in samples.iter().zip(occupied) {
                assert_eq!(sample.opcode, spec.opcode.as_usize());
                assert_eq!(sample.segment_index, segment as u64);
                assert_eq!(sample.rows_used, rows);
                assert_eq!(sample.record_bytes, rows * size_of::<Record>());
                assert_eq!(
                    sample.trace_bytes,
                    rows.next_power_of_two() * width * size_of::<F>()
                );
                assert_eq!(
                    sample.reduction_mask_bytes > 0,
                    segment == 1 && operation != Operation::Setup
                );
            }
        }
    }
}
