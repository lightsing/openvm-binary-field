use std::{collections::BTreeMap, ptr, sync::Arc, time::Instant};

use eyre::{Result, ensure};
use openvm_binary_field_model::{CLASS_OFFSET, Operation};
use openvm_circuit::{
    arch::{
        ContinuationVmProof, Executor, MeteredExecutor, PreflightExecutionOutput,
        PreflightExecutor, VirtualMachine, VmBuilder, VmExecutionConfig, VmInstance,
        hasher::poseidon2::vm_poseidon2_hasher, instructions::exe::VmExe,
    },
    openvm_stark_sdk::openvm_stark_backend::StarkEngine,
    system::memory::merkle::public_values::{UserPublicValuesProof, extract_public_values},
};
use openvm_sdk::{F, SC, StdIn, keygen::AppProvingKey, prover::vm::new_local_prover};
use serde_json::{Value, json};

use crate::{Device, Kind, config::Cpu, input::Case};

#[cfg(feature = "cuda")]
use crate::BinaryBackend;

#[cfg(feature = "cuda")]
mod trace_spans;

pub fn ns(start: Instant) -> u64 {
    start
        .elapsed()
        .as_nanos()
        .try_into()
        .expect("timing overflow")
}

pub fn binary_slots() -> [(&'static str, usize); 5] {
    [
        ("k_mul", CLASS_OFFSET + Operation::Mul.function(0)),
        ("k_setup", CLASS_OFFSET + Operation::Setup.function(0)),
        ("e_mul", CLASS_OFFSET + Operation::Mul.function(1)),
        ("e_setup", CLASS_OFFSET + Operation::Setup.function(1)),
        ("e_mul_k", CLASS_OFFSET + Operation::MulBase.function(1)),
    ]
}

fn binary_rows<E: StarkEngine<SC = SC>, B: VmBuilder<E>>(
    vm: &VirtualMachine<E, B>,
    kind: Kind,
    heights: &[Vec<u32>],
) -> Result<BTreeMap<&'static str, u64>> {
    if kind == Kind::Baseline {
        return Ok(BTreeMap::new());
    }
    let map = vm.executor_idx_to_air_idx();
    let inventory = vm.config().create_executors()?;
    binary_slots()
        .into_iter()
        .map(|(name, opcode)| {
            let executor = inventory
                .get_executor(openvm_circuit::arch::instructions::VmOpcode::from_usize(
                    opcode,
                ))
                .ok_or_else(|| eyre::eyre!("missing executor for {name}"))?;
            let index = inventory
                .executors()
                .iter()
                .position(|other| ptr::eq(executor, other))
                .ok_or_else(|| eyre::eyre!("executor index unavailable for {name}"))?;
            let air = map[index];
            Ok((
                name,
                heights.iter().map(|height| u64::from(height[air])).sum(),
            ))
        })
        .collect()
}

fn require_coverage(rows: &BTreeMap<&'static str, u64>, kind: Kind, case: &Case) -> Result<()> {
    if kind == Kind::Binary && case.name == "aggregate-native" {
        ensure!(
            rows.len() == binary_slots().len() && rows.values().all(|&rows| rows > 0),
            "native aggregate did not exercise every binary opcode: {rows:?}"
        );
    }
    Ok(())
}

pub fn meter<B>(
    builder: B,
    pk: &AppProvingKey<B::VmConfig>,
    exe: Arc<VmExe<F>>,
    case: &Case,
    kind: Kind,
) -> Result<Value>
where
    B: VmBuilder<Cpu>,
    <B::VmConfig as VmExecutionConfig<F>>::Executor: Executor<F> + MeteredExecutor<F>,
{
    let input = case.stdin()?;
    let (pure, pure_ns) = timed(Device::Cpu, || {
        let executor = openvm_circuit::arch::VmExecutor::new(pk.vm_config().clone())?;
        let state = executor.instance(&exe)?.execute(input.clone(), None)?;
        Ok(extract_public_values(
            pk.num_public_values(),
            &state.memory.memory,
        ))
    })?;
    case.check_output(&pure)?;

    let instance = new_local_prover::<Cpu, _>(builder, &pk.app_vm_pk, exe.clone())?;
    let vm = &instance.vm;
    let ((cost, cost_state), cost_ns) = timed(Device::Cpu, || {
        let ctx = vm.build_metered_cost_ctx();
        Ok(vm
            .metered_cost_interpreter(&exe)?
            .execute_metered_cost(input.clone(), ctx)?)
    })?;
    case.check_output(&extract_public_values(
        pk.num_public_values(),
        &cost_state.memory.memory,
    ))?;

    let ((segments, final_state), segmented_ns) = timed(Device::Cpu, || {
        let ctx = vm.build_metered_ctx(&exe);
        Ok(vm.metered_interpreter(&exe)?.execute_metered(input, ctx)?)
    })?;
    case.check_output(&extract_public_values(
        pk.num_public_values(),
        &final_state.memory.memory,
    ))?;
    let heights = segments
        .iter()
        .map(|s| s.trace_heights.clone())
        .collect::<Vec<_>>();
    let rows = binary_rows(vm, kind, &heights)?;
    require_coverage(&rows, kind, case)?;
    Ok(json!({
        "pure_ns": pure_ns, "metered_cost_ns": cost_ns, "segmented_meter_ns": segmented_ns,
        "public_values": hex::encode(pure),
        "metered_instructions": cost.instret, "metered_cells": cost.cost,
        "segment_count": segments.len(), "binary_opcode_rows": rows,
        "air_names_indexed": vm.air_names().collect::<Vec<_>>(), "segments": segments,
    }))
}

pub fn sync(device: Device) -> Result<()> {
    match device {
        Device::Cpu => Ok(()),
        #[cfg(feature = "cuda")]
        Device::Cuda => openvm_cuda_common::stream::device_synchronize()
            .map_err(|error| eyre::eyre!("CUDA device synchronization failed: {error:?}")),
    }
}

fn timed<T>(device: Device, action: impl FnOnce() -> Result<T>) -> Result<(T, u64)> {
    let start = Instant::now();
    let value = action()?;
    sync(device)?;
    Ok((value, ns(start)))
}

#[cfg(feature = "cuda")]
fn check_gpu_samples(
    samples: &[openvm_binary_field::GpuTraceMetrics],
    rows: &BTreeMap<&'static str, u64>,
    segments: &[Value],
) -> Result<()> {
    let mut used_rows = BTreeMap::new();
    let mut sample_counts = vec![0; segments.len()];
    for sample in samples {
        let segment = usize::try_from(sample.segment_index)?;
        let count = sample_counts
            .get_mut(segment)
            .ok_or_else(|| eyre::eyre!("unexpected full-GPU segment {segment}"))?;
        ensure!(
            sample.rows_used > 0,
            "empty full-GPU sample for opcode {} in segment {segment}",
            sample.opcode
        );
        *count += 1;
        *used_rows.entry(sample.opcode).or_insert(0) += sample.rows_used as u64;
    }
    for (name, opcode) in binary_slots() {
        let sampled = used_rows.remove(&opcode).unwrap_or_default();
        let metered = rows[name];
        ensure!(
            sampled == metered,
            "{name} full-GPU rows differ from metered rows: {sampled} sampled, {metered} metered"
        );
    }
    ensure!(
        used_rows.is_empty(),
        "unexpected full-GPU opcodes: {:?}",
        used_rows.keys()
    );
    for (index, (row, count)) in segments.iter().zip(sample_counts).enumerate() {
        ensure!(
            row["binary_chip_wall_intervals_ns"]
                .as_array()
                .is_some_and(|spans| spans.len() == count),
            "segment {index} BinaryAir timing span count differs from its {count} full-GPU samples"
        );
    }
    Ok(())
}

// Phase boundaries adapted from OpenVM v2.0.0 crates/vm/src/arch/vm.rs,
// VmInstance::prove_continuations, revision 15a7ab6baed03d75050dbef2bbad4b4e98fb8dba.
// The final public-values Merkle proof follows the upstream construction.
pub fn prove<E, B>(
    instance: &mut VmInstance<E, B>,
    input: StdIn,
    device: Device,
    kind: Kind,
    #[cfg(feature = "cuda")] binary_backend: Option<BinaryBackend>,
) -> Result<(ContinuationVmProof<SC>, Value)>
where
    E: StarkEngine<SC = SC>,
    B: VmBuilder<E>,
    <B::VmConfig as VmExecutionConfig<F>>::Executor:
        Executor<F> + MeteredExecutor<F> + PreflightExecutor<F, B::RecordArena>,
{
    let start = Instant::now();
    let ((), reset_ns) = timed(device, || {
        instance.reset_state(input.clone());
        Ok(())
    })?;
    let mut state = instance.state_mut().take();
    let exe = instance.exe().clone();
    let vm = &mut instance.vm;
    let (segments, meter_ns) = timed(device, || {
        let ctx = vm.build_metered_ctx(&exe);
        let interpreter = vm.metered_interpreter(&exe)?;
        let (segments, _) = interpreter.execute_metered(input, ctx)?;
        Ok(segments)
    })?;
    let mut proofs = Vec::with_capacity(segments.len());
    let mut times = Vec::with_capacity(segments.len());
    #[cfg(feature = "cuda")]
    match binary_backend {
        Some(BinaryBackend::Hybrid) => openvm_binary_field::reset_hybrid_metrics(),
        Some(BinaryBackend::FullGpu) => openvm_binary_field::reset_gpu_metrics(),
        None => {}
    }
    for (index, segment) in segments.iter().enumerate() {
        let from_state = state.take().expect("previous segment VM state");
        let ((), init_memory_ns) = timed(device, || {
            vm.transport_init_memory_to_device(&from_state.memory);
            Ok(())
        })?;
        let (
            PreflightExecutionOutput {
                system_records,
                record_arenas,
                to_state,
            },
            preflight_ns,
        ) = timed(device, || {
            Ok(vm.execute_preflight(
                &mut instance.interpreter,
                from_state,
                Some(segment.num_insns),
                &segment.trace_heights,
            )?)
        })?;
        state = Some(to_state);

        let generate = || {
            timed(device, || {
                Ok(vm.generate_proving_ctx(system_records, record_arenas)?)
            })
        };
        #[cfg(feature = "cuda")]
        let ((ctx, trace_ns), binary_spans) = if device == Device::Cuda && kind == Kind::Binary {
            trace_spans::record(generate)?
        } else {
            (generate()?, Vec::new())
        };
        #[cfg(not(feature = "cuda"))]
        let (ctx, trace_ns) = generate()?;

        let (proof, prove_ns) = timed(device, || {
            vm.engine
                .prove(vm.pk(), ctx)
                .map_err(|error| eyre::eyre!("segment {index} proof failed: {error}"))
        })?;
        proofs.push(proof);
        #[allow(unused_mut)]
        let mut row = json!({
            "segment": index, "instructions": segment.num_insns, "initial_memory_upload_ns": init_memory_ns,
            "preflight_ns": preflight_ns, "full_trace_generation_ns": trace_ns, "stark_prove_ns": prove_ns,
            "remaining_trace_generation_ns": trace_ns,
        });
        #[cfg(feature = "cuda")]
        if device == Device::Cuda && kind == Kind::Binary {
            let wall: u64 = binary_spans.iter().copied().sum();
            row["binary_chip_wall_intervals_ns"] = json!(binary_spans);
            row["remaining_trace_generation_ns"] = json!(
                trace_ns
                    .checked_sub(wall)
                    .ok_or_else(|| eyre::eyre!("binary chip durations exceed full trace stage"))?
            );
        }
        times.push(row);
    }
    let final_state = state.expect("final segment VM state");
    let (user_public_values, public_values_ns) = timed(device, || {
        let config = vm.config().as_ref();
        let tree = vm
            .memory_top_tree()
            .ok_or_else(|| eyre::eyre!("missing final memory top tree"))?;
        Ok(UserPublicValuesProof::compute(
            config.memory_config.memory_dimensions(),
            config.num_public_values,
            &vm_poseidon2_hasher(),
            &final_state.memory.memory,
            tree,
        ))
    })?;
    let proving_ns = ns(start);
    *instance.state_mut() = Some(final_state);

    let heights = segments
        .iter()
        .map(|s| s.trace_heights.clone())
        .collect::<Vec<_>>();
    let rows = binary_rows(&instance.vm, kind, &heights)?;
    #[allow(unused_mut)]
    let mut report = json!({
        "reset_ns": reset_ns, "meter_ns": meter_ns, "user_public_values_merkle_proof_ns": public_values_ns,
        "proving_wall_ns": proving_ns, "segment_count": times.len(), "segments": times,
        "binary_opcode_rows": rows,
    });
    #[cfg(feature = "cuda")]
    if matches!(binary_backend, Some(BinaryBackend::Hybrid)) {
        let samples = openvm_binary_field::snapshot_hybrid_metrics();
        let mut used_rows = BTreeMap::new();
        for sample in &samples {
            *used_rows.entry(sample.opcode).or_insert(0) += sample.rows_used as u64;
        }
        ensure!(
            samples.len() == segments.len() * binary_slots().len(),
            "missing hybrid segment/opcode timing samples"
        );
        for (name, opcode) in binary_slots() {
            ensure!(
                used_rows.get(&opcode) == rows.get(name),
                "{name} hybrid rows differ from metered rows"
            );
        }
        for (index, row) in times.iter().enumerate() {
            let nonempty = samples
                .iter()
                .filter(|s| s.segment_index == index as u64 && s.rows_used > 0)
                .count();
            ensure!(
                row["binary_chip_wall_intervals_ns"]
                    .as_array()
                    .is_some_and(|v| v.len() == nonempty),
                "segment {index} binary chip timing spans and backend invocation counts differ"
            );
        }
        report["hybrid_chip_samples"] = json!(samples);
    } else if matches!(binary_backend, Some(BinaryBackend::FullGpu)) {
        let samples = openvm_binary_field::snapshot_gpu_metrics();
        check_gpu_samples(&samples, &rows, &times)?;
        report["gpu_chip_samples"] = json!(samples);
    } else if device == Device::Cuda && kind == Kind::Baseline {
        report["hybrid_chip_samples"] = json!([]);
    }
    Ok((
        ContinuationVmProof {
            per_segment: proofs,
            user_public_values,
        },
        report,
    ))
}
