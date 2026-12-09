//! CPU binary-field trace generation with completed uploads to the OpenVM CUDA prover.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    time::Instant,
};

use openvm_circuit::{
    arch::{
        AirInventory, ChipInventory, ChipInventoryError, DenseRecordArena, VmBuilder,
        VmChipComplex, VmChipWrapper,
    },
    openvm_cuda_backend::{
        base::DeviceMatrix, data_transporter::transport_matrix_h2d_col_major,
        BabyBearPoseidon2GpuEngine, GpuBackend,
    },
    system::{
        cuda::{extensions::get_inventory_range_checker, SystemChipInventoryGPU},
        memory::SharedMemoryHelper,
    },
};
use openvm_circuit_primitives::Chip;
use openvm_rv32im_circuit::Rv32ImGpuBuilder;
use serde::Serialize;

use crate::{
    air::{BinaryAir, BinaryFiller},
    execution::{InstructionSpec, Record},
    memory_limit,
    records::dense_to_matrix,
    stark::{
        p3_air::BaseAir,
        prover::{AirProvingContext, ColMajorMatrix},
        EngineDeviceCtx,
    },
    BabyBear, BabyBearPoseidon2Config, BinaryFields, BinaryVmConfig, CpuBackend,
};
use openvm_binary_field_model::{CLASS_OFFSET, OPCODES_PER_FIELD};

type GpuEngine = BabyBearPoseidon2GpuEngine;
type DeviceCtx = EngineDeviceCtx<GpuEngine>;

static NEXT_PROVER_INSTANCE: AtomicU64 = AtomicU64::new(0);
static TRACE_METRICS: Mutex<Vec<HybridTraceMetrics>> = Mutex::new(Vec::new());

/// One binary-field chip invocation. All durations are host wall-clock nanoseconds.
///
/// Segment indices count trace-generation invocations from chip construction, including empty
/// arenas. Aggregate durations are sums of work intervals, which may overlap across provers.
/// Upload time includes allocation, staging, enqueueing, and completion synchronization.
/// It excludes the separately measured initial wait for prior work on the same stream.
/// Concurrent submissions to that shared stream can extend the upload interval, so this is
/// blocking completion wall time, not pure copy time or CUDA-event transfer duration.
#[derive(Clone, Debug, Serialize)]
pub struct HybridTraceMetrics {
    pub prover_instance_id: u64,
    pub segment_index: u64,
    pub field_index: usize,
    pub opcode: usize,
    pub operation: &'static str,
    pub rows_used: usize,
    pub width: usize,
    pub height: usize,
    pub record_bytes: usize,
    pub trace_bytes: usize,
    pub trace_phase_wall_ns: u64,
    pub record_conversion_ns: u64,
    pub cpu_tracegen_ns: u64,
    pub row_to_column_ns: u64,
    pub pre_upload_wait_ns: u64,
    pub completed_h2d_ns: u64,
}

/// Clear recorded samples. Call while no proof generation is in flight.
/// Existing chips retain their segment counters and prover instance identity.
pub fn reset_hybrid_metrics() {
    TRACE_METRICS.lock().unwrap().clear();
}

/// Clone completed samples, including empty chip invocations.
/// Call after proof generation and stream synchronization for a complete run.
pub fn snapshot_hybrid_metrics() -> Vec<HybridTraceMetrics> {
    TRACE_METRICS.lock().unwrap().clone()
}

fn elapsed_ns(start: Instant) -> u64 {
    start
        .elapsed()
        .as_nanos()
        .try_into()
        .expect("duration exceeds u64 nanoseconds")
}

struct BinaryHybridChip {
    cpu: VmChipWrapper<BabyBear, BinaryFiller>,
    spec: InstructionSpec,
    width: usize,
    device: DeviceCtx,
    prover_instance_id: u64,
    segment: AtomicU64,
}

impl Chip<DenseRecordArena, GpuBackend> for BinaryHybridChip {
    fn generate_proving_ctx(&self, arena: DenseRecordArena) -> AirProvingContext<GpuBackend> {
        let phase_start = Instant::now();
        let record_bytes = arena.allocated().len();
        assert_eq!(record_bytes % size_of::<Record>(), 0);
        let rows_used = record_bytes / size_of::<Record>();
        let mut sample = HybridTraceMetrics {
            prover_instance_id: self.prover_instance_id,
            segment_index: self.segment.fetch_add(1, Ordering::Relaxed),
            field_index: (self.spec.opcode.as_usize() - CLASS_OFFSET) / OPCODES_PER_FIELD,
            opcode: self.spec.opcode.as_usize(),
            operation: self.spec.name(),
            rows_used,
            width: self.width,
            height: if rows_used == 0 {
                0
            } else {
                rows_used.next_power_of_two()
            },
            record_bytes,
            trace_bytes: 0,
            trace_phase_wall_ns: 0,
            record_conversion_ns: 0,
            cpu_tracegen_ns: 0,
            row_to_column_ns: 0,
            pre_upload_wait_ns: 0,
            completed_h2d_ns: 0,
        };
        sample.trace_bytes = sample
            .height
            .checked_mul(sample.width)
            .and_then(|cells| cells.checked_mul(size_of::<BabyBear>()))
            .expect("binary-field trace byte size overflow");
        if rows_used == 0 {
            sample.trace_phase_wall_ns = elapsed_ns(phase_start);
            TRACE_METRICS.lock().unwrap().push(sample);
            return AirProvingContext::simple_no_pis(DeviceMatrix::dummy());
        }

        let start = Instant::now();
        let matrix_arena = dense_to_matrix::<BabyBear>(arena, self.width);
        sample.record_conversion_ns = elapsed_ns(start);

        let start = Instant::now();
        let cpu_ctx = Chip::<_, CpuBackend<BabyBearPoseidon2Config>>::generate_proving_ctx(
            &self.cpu,
            matrix_arena,
        );
        sample.cpu_tracegen_ns = elapsed_ns(start);
        assert!(cpu_ctx.cached_mains.is_empty());

        let start = Instant::now();
        let columns = ColMajorMatrix::from_row_major(&cpu_ctx.common_main);
        sample.row_to_column_ns = elapsed_ns(start);
        // Release the row-major buffer before uploading the transposed matrix.
        drop(cpu_ctx.common_main);

        let start = Instant::now();
        self.device
            .stream
            .synchronize()
            .expect("binary-field pre-upload synchronization failed");
        sample.pre_upload_wait_ns = elapsed_ns(start);

        let start = Instant::now();
        // The pinned transport routine synchronizes its explicit stream before returning.
        let trace = transport_matrix_h2d_col_major(&columns, &self.device)
            .expect("binary-field trace upload failed");
        self.device
            .stream
            .synchronize()
            .expect("binary-field upload synchronization failed");
        sample.completed_h2d_ns = elapsed_ns(start);
        sample.trace_phase_wall_ns = elapsed_ns(phase_start);
        TRACE_METRICS.lock().unwrap().push(sample);

        AirProvingContext {
            cached_mains: vec![],
            common_main: trace,
            public_values: cpu_ctx.public_values,
        }
    }
}

/// Appends binary-field hybrid chips to an inventory built with OpenVM's SystemGpuBuilder.
///
/// The shared range checker must be hybrid. OpenVM merges CPU and GPU multiplicities when its
/// range-checker chip runs last, atomically drains CPU counts, and zeros GPU counts for reuse.
#[derive(Clone, Copy, Default)]
pub struct BinaryHybridGpuProverExt;

impl BinaryHybridGpuProverExt {
    pub fn extend_prover(
        &self,
        fields: &BinaryFields,
        inventory: &mut ChipInventory<BabyBearPoseidon2Config, DenseRecordArena, GpuBackend>,
    ) -> Result<(), ChipInventoryError> {
        let gpu_range = get_inventory_range_checker(inventory);
        let cpu_range =
            gpu_range
                .cpu_chip
                .clone()
                .ok_or_else(|| ChipInventoryError::ChipNotFound {
                    name: "hybrid VariableRangeCheckerChipGPU with CPU multiplicities".into(),
                })?;
        let memory = SharedMemoryHelper::new(cpu_range.clone(), inventory.timestamp_max_bits());
        let prover_instance_id = NEXT_PROVER_INSTANCE.fetch_add(1, Ordering::Relaxed);
        for spec in fields.specs(memory_limit(inventory.config())) {
            let air: &BinaryAir = inventory.next_air()?;
            let width = <BinaryAir as BaseAir<BabyBear>>::width(air);
            let cpu = VmChipWrapper::new(air.filler(cpu_range.clone()), memory.clone());
            inventory.add_executor_chip(BinaryHybridChip {
                cpu,
                spec,
                width,
                device: gpu_range.device_ctx.clone(),
                prover_instance_id,
                segment: AtomicU64::new(0),
            });
        }
        Ok(())
    }
}

/// Uses OpenVM's GPU system and RV32IM chips with CPU binary-field trace generation.
#[derive(Clone, Copy, Default)]
pub struct BinaryHybridGpuBuilder;

impl VmBuilder<GpuEngine> for BinaryHybridGpuBuilder {
    type VmConfig = BinaryVmConfig;
    type RecordArena = DenseRecordArena;
    type SystemChipInventory = SystemChipInventoryGPU;

    fn create_chip_complex(
        &self,
        config: &Self::VmConfig,
        circuit: AirInventory<BabyBearPoseidon2Config>,
        device: &EngineDeviceCtx<GpuEngine>,
    ) -> Result<
        VmChipComplex<
            BabyBearPoseidon2Config,
            DenseRecordArena,
            GpuBackend,
            SystemChipInventoryGPU,
        >,
        ChipInventoryError,
    > {
        let mut complex = VmBuilder::<GpuEngine>::create_chip_complex(
            &Rv32ImGpuBuilder,
            &config.rv32,
            circuit,
            device,
        )?;
        BinaryHybridGpuProverExt.extend_prover(&config.binary, &mut complex.inventory)?;
        Ok(complex)
    }
}
