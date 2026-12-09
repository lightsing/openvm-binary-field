//! Replay the pinned CUDA segmentation model with the host interpreter.

mod events;

use std::{fs, path::Path, time::Instant};

use eyre::{Result, ensure};
use openvm_circuit::{
    arch::{
        CONNECTOR_AIR_ID, MeteredExecutor, PROGRAM_AIR_ID, SystemConfig, VmBuilder,
        VmCircuitConfig, VmExecutionConfig, VmExecutor,
        execution_mode::{
            MeteredCtxInputs, Segment, SegmentationLimits,
            metered::segment_ctx::DEFAULT_SEGMENT_CHECK_INSNS,
        },
    },
    openvm_stark_sdk::openvm_stark_backend::{
        memory_metering::ProvingMemoryConfig, p3_field::PrimeField32, prover::MatrixDimensions,
    },
    primitives::{
        bitwise_op_lookup::BitwiseOperationLookupAir, range_tuple::RangeTupleCheckerAir,
        var_range::VariableRangeCheckerAir,
    },
    system::memory::merkle::public_values::extract_public_values,
};
use openvm_sdk::{F, SC};
use openvm_sdk_config::SdkVmCpuBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    AppFiles, FrozenExe, Kind, LIMIT, REV, THREADS,
    config::{Cpu, LeanCpuBuilder},
    input::Selection,
    measure::ns,
    sha, write_json,
};

const STARK_REV: &str = "16d60de724c21dcadfde7d8315a1db507e5832d7";
// cuda-backend/src/device.rs: GpuDevice::new leaves this GpuProverConfig default alone.
const GPU_CACHE_RS_CODE_MATRIX: bool = false;

#[derive(Deserialize)]
struct ReferenceTiming {
    device: String,
    verified: bool,
    openvm_rev: String,
    kind: Kind,
    batch: usize,
    case: String,
    input_sha256: String,
    known_executable: FrozenExe,
    expected_exe_receipt_sha256: String,
    segment_max_memory_bytes: usize,
    app_security_bits: usize,
    threads: usize,
    expected_public_values: String,
    actual_public_values: String,
    runner_sha256: String,
    execution_and_proving: ReferenceExecution,
}

#[derive(Deserialize)]
struct ReferenceExecution {
    segment_count: usize,
    segments: Vec<ReferenceSegment>,
}

#[derive(Deserialize)]
struct ReferenceSegment {
    segment: usize,
    instructions: u64,
}

#[derive(Serialize)]
struct AirModel {
    air_id: usize,
    name: String,
    width: usize,
    interactions: usize,
    need_rot: bool,
    constant_trace_height: Option<usize>,
    constant_height_source: Option<&'static str>,
}

pub fn run(app: AppFiles, selection: Selection, reference_path: &Path, out: &Path) -> Result<()> {
    match app.kind {
        Kind::Baseline => replay(SdkVmCpuBuilder, app, selection, reference_path, out),
        Kind::Binary => replay(LeanCpuBuilder, app, selection, reference_path, out),
    }
}

fn replay<B>(
    builder: B,
    app: AppFiles,
    selection: Selection,
    reference_path: &Path,
    out: &Path,
) -> Result<()>
where
    B: VmBuilder<Cpu>,
    B::VmConfig: AsMut<SystemConfig>,
    <B::VmConfig as VmExecutionConfig<F>>::Executor: MeteredExecutor<F>,
{
    let batch = selection.batch.size();
    ensure!(batch == 128, "GPU model replay requires N128");
    let (pk, _, exe, receipt) = app.load::<B::VmConfig>()?;
    let case = selection.get()?;
    ensure!(
        !case.expected_failure && case.expected_commitment.is_some(),
        "GPU model replay requires a frozen successful case"
    );
    let input = case.stdin()?;
    let input_sha256 = case.sha256()?;
    let receipt_sha256 = sha(&app.expected_exe)?;
    let reference_bytes = fs::read(reference_path)?;
    let reference: ReferenceTiming = serde_json::from_slice(&reference_bytes)?;
    ensure!(
        reference.device == "cuda"
            && reference.verified
            && reference.openvm_rev == REV
            && reference.kind == app.kind
            && reference.batch == batch
            && reference.case == case.name
            && reference.input_sha256 == input_sha256
            && reference.known_executable == receipt
            && reference.expected_exe_receipt_sha256 == receipt_sha256
            && reference.segment_max_memory_bytes == LIMIT
            && reference.app_security_bits == 100
            && reference.threads == THREADS
            && Some(&reference.expected_public_values) == case.expected_commitment.as_ref(),
        "CUDA reference differs from the frozen case, artifacts or proving settings: {}",
        reference_path.display()
    );
    case.check_output(&hex::decode(&reference.actual_public_values)?)?;
    let expected = &reference.execution_and_proving;
    ensure!(
        expected.segment_count == expected.segments.len()
            && expected.segment_count > 0
            && expected
                .segments
                .iter()
                .enumerate()
                .all(|(index, segment)| { segment.segment == index && segment.instructions > 0 }),
        "invalid CUDA reference segment list"
    );

    let config = pk.vm_config();
    let system = config.as_ref();
    let params = pk.app_vm_pk.get_params();
    let protocol = SC::default_from_params(params.clone());
    let memory = ProvingMemoryConfig::from_protocol_config(&protocol, GPU_CACHE_RS_CODE_MATRIX);
    let limits = SegmentationLimits {
        max_trace_height_bits: params.log_stacked_height().try_into()?,
        max_memory: system.segmentation_max_memory,
        max_interactions: F::ORDER_U32,
    };

    // Both pinned SDK builders consume the same circuit AIR inventory in the same extension
    // order. Use CPU chips to obtain the shared executor mapping and cross-check table heights.
    // GPU heights used by the model are derived independently below.
    let circuit = config.create_airs()?;
    let complex = builder.create_chip_complex(config, circuit.clone(), &())?;
    let executor_map = complex.inventory.executor_idx_to_air_idx();
    let cpu_heights = complex.inventory.constant_trace_heights();
    drop(complex);
    let frozen_airs = &pk.app_vm_pk.vm_pk.per_air;
    ensure!(
        circuit.num_airs() == frozen_airs.len(),
        "frozen AIR count differs from inventory"
    );
    let air_model = circuit
        .into_airs()
        .zip(frozen_airs)
        .enumerate()
        .map(|(air_id, (air, key))| {
            ensure!(air.name() == key.air_name, "frozen AIR order differs at index {air_id}");
            let air_type = air.as_any();
            // The only other pinned chip with a height override is the deferral count chip.
            ensure!(
                !key.air_name.contains("Deferral"),
                "CUDA height audit does not cover AIR {}",
                key.air_name
            );
            let (chip_height, chip_source) = if let Some(range) =
                air_type.downcast_ref::<VariableRangeCheckerAir>()
            {
                // SystemGpuBuilder inserts this hybrid chip in the same first extension slot
                // as SystemCpuBuilder. The CUDA buffer length is the CPU count length.
                (Some(1 << (range.range_max_bits() + 1)), Some("cuda_variable_range_table"))
            } else if air_type.is::<BitwiseOperationLookupAir<8>>() {
                (Some(1 << (2 * 8)), Some("cuda_byte_bitwise_table"))
            } else if let Some(tuple) = air_type.downcast_ref::<RangeTupleCheckerAir<2>>() {
                (Some(tuple.bus.sizes.iter().product::<u32>() as usize), Some("cuda_range_tuple_table"))
            } else {
                (None, None)
            };
            ensure!(
                chip_height == cpu_heights[air_id],
                "CUDA and CPU chip-height audit differs for AIR {air_id} ({}): CUDA {chip_height:?}, CPU {:?}",
                key.air_name,
                cpu_heights[air_id]
            );
            // GPU PK transport unpacks matrix 0 and uses its original height in DeviceMatrix.
            // Preserve VirtualMachine::build_metered_ctx's precedence over chip-reported rows.
            let (constant_trace_height, constant_height_source) = match air_id {
                PROGRAM_AIR_ID => (Some(exe.program.num_defined_instructions()), Some("program")),
                CONNECTOR_AIR_ID => (Some(2), Some("connector")),
                _ => match &key.preprocessed_data {
                    Some(data) => (Some(data.mat_view(0).height()), Some("frozen_pk_preprocessed")),
                    None => (chip_height, chip_source),
                },
            };
            Ok(AirModel {
                air_id,
                name: key.air_name.clone(),
                width: key.vk.params.width.total_width(),
                interactions: key.vk.symbolic_constraints.interactions.len(),
                need_rot: key.vk.params.need_rot,
                constant_trace_height,
                constant_height_source,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let executor = VmExecutor::new(config.clone())?;
    let ctx = executor.build_metered_ctx(
        MeteredCtxInputs {
            air_names: &air_model
                .iter()
                .map(|air| air.name.clone())
                .collect::<Vec<_>>(),
            widths: &air_model.iter().map(|air| air.width).collect::<Vec<_>>(),
            interactions: &air_model
                .iter()
                .map(|air| air.interactions)
                .collect::<Vec<_>>(),
            need_rot: &air_model.iter().map(|air| air.need_rot).collect::<Vec<_>>(),
            constant_trace_heights: &air_model
                .iter()
                .map(|air| air.constant_trace_height)
                .collect::<Vec<_>>(),
            segmentation_limits: limits,
        },
        memory,
    );
    let interpreter = executor.metered_instance(&exe, &executor_map)?;
    let start = Instant::now();
    let ((segments, final_state), raw_events) =
        events::capture(|| Ok(interpreter.execute_metered(input, ctx)?))?;
    let segmented_meter_ns = ns(start);
    let output = extract_public_values(pk.num_public_values(), &final_state.memory.memory);
    case.check_output(&output)?;
    let public_values = hex::encode(output);
    ensure!(
        public_values == reference.actual_public_values,
        "public values differ from CUDA reference"
    );
    let diagnostics = events::diagnose(&raw_events, &segments)?;
    let mismatches = compare_segments(&segments, expected);

    write_json(
        out,
        &json!({
            "schema": "openvm-gpu-segmentation-replay/v1",
            "execution": "cpu_replay_of_cuda_segmentation_model",
            "host_os": std::env::consts::OS, "host_arch": std::env::consts::ARCH,
            "openvm_rev": REV, "stark_backend_rev": STARK_REV,
            "kind": app.kind, "batch": batch, "case": case.name, "threads": THREADS,
            "input_sha256": input_sha256, "known_executable": receipt,
            "expected_exe_receipt_sha256": receipt_sha256,
            "expected_public_values": case.expected_commitment,
            "actual_public_values": public_values,
            "public_values_match": true, "segmented_meter_ns": segmented_meter_ns,
            "model": {
                "protocol_params": params,
                "max_trace_height_bits": limits.max_trace_height_bits,
                "max_trace_height": 1u32 << limits.max_trace_height_bits,
                "max_memory_bytes": limits.max_memory,
                "max_interactions": limits.max_interactions,
                "segment_check_insns": DEFAULT_SEGMENT_CHECK_INSNS,
                "proving_memory_config": {
                    "cache_rs_code_matrix": memory.cache_rs_code_matrix,
                    "base_field_size": memory.base_field_size,
                    "extension_degree": memory.extension_degree,
                    "log_blowup": memory.log_blowup,
                    "l_skip": memory.l_skip,
                    "max_constraint_degree": memory.max_constraint_degree,
                },
                "airs": air_model, "executor_idx_to_air_idx": executor_map,
            },
            "reference": {
                "path": reference_path,
                "timing_sha256": hex::encode(Sha256::digest(reference_bytes)),
                "runner_sha256": reference.runner_sha256,
                "segment_count": expected.segment_count,
                "all_segment_instruction_counts_match": mismatches.is_empty(),
                "mismatches": mismatches,
            },
            "segment_count": segments.len(), "segments": segments,
            "diagnostics": diagnostics, "raw_events": raw_events,
        }),
    )?;
    ensure!(
        mismatches.is_empty(),
        "CUDA segmentation mismatch ({} replay segments, {} reference segments): {}; full report: {}",
        segments.len(),
        expected.segment_count,
        mismatches.first().unwrap(),
        out.display()
    );
    Ok(())
}

fn compare_segments(actual: &[Segment], expected: &ReferenceExecution) -> Vec<Value> {
    (0..actual.len().max(expected.segment_count))
        .filter_map(|index| {
            let replay = actual.get(index).map(|segment| segment.num_insns);
            let cuda = expected
                .segments
                .get(index)
                .map(|segment| segment.instructions);
            (replay != cuda).then(|| {
                json!({"segment": index, "replay_instructions": replay, "cuda_instructions": cuda})
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_each_instruction_count_even_when_segment_counts_match() {
        let actual = [
            Segment::new(0, 1000, vec![]),
            Segment::new(1000, 900, vec![]),
        ];
        let mut reference = ReferenceExecution {
            segment_count: 2,
            segments: vec![
                ReferenceSegment {
                    segment: 0,
                    instructions: 1000,
                },
                ReferenceSegment {
                    segment: 1,
                    instructions: 900,
                },
            ],
        };
        assert!(compare_segments(&actual, &reference).is_empty());
        reference.segments[1].instructions = 901;
        assert_eq!(
            compare_segments(&actual, &reference),
            vec![json!({"segment": 1, "replay_instructions": 900, "cuda_instructions": 901})]
        );
        assert_eq!(compare_segments(&actual[..1], &reference).len(), 1);
    }
}
