//! Device trace generation from binary-field preflight records.

use std::{
    ffi::c_void,
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use openvm_binary_field_model::{CLASS_OFFSET, OPCODES_PER_FIELD};
use openvm_circuit::{
    arch::{
        AirInventory, ChipInventory, ChipInventoryError, DenseRecordArena, VmBuilder, VmChipComplex,
    },
    openvm_cuda_backend::{base::DeviceMatrix, BabyBearPoseidon2GpuEngine, GpuBackend},
    system::cuda::{extensions::get_inventory_range_checker, SystemChipInventoryGPU},
};
use openvm_circuit_primitives::{var_range::VariableRangeCheckerChipGPU, Chip};
use openvm_cuda_common::{
    copy::MemCopyH2D,
    d_buffer::DeviceBuffer,
    error::check,
    stream::{cudaStream_t, GpuDeviceCtx},
};
use openvm_rv32im_circuit::Rv32ImGpuBuilder;
use serde::Serialize;

use crate::{
    air::{cuda::GpuPlan, BinaryAir},
    execution::{InstructionSpec, Record},
    memory_limit,
    stark::{p3_air::BaseAir, prover::AirProvingContext, EngineDeviceCtx},
    BabyBear, BabyBearPoseidon2Config, BinaryFields, BinaryVmConfig,
};

type GpuEngine = BabyBearPoseidon2GpuEngine;

extern "C" {
    fn openvm_binary_field_tracegen(
        trace: *mut BabyBear,
        height: usize,
        width: u32,
        records: *const u8,
        rows_used: usize,
        plan: *const GpuPlan,
        masks: *const u64,
        counts: *mut u32,
        stream: cudaStream_t,
    ) -> i32;

    fn cudaLaunchHostFunc(
        stream: cudaStream_t,
        callback: unsafe extern "C" fn(*mut c_void),
        owner: *mut c_void,
    ) -> i32;
}

static NEXT_PROVER_INSTANCE: AtomicU64 = AtomicU64::new(0);
static RECORD_METRICS: AtomicBool = AtomicBool::new(false);
static TRACE_METRICS: Mutex<Vec<GpuTraceMetrics>> = Mutex::new(Vec::new());

/// Sizes for one submitted binary-field trace. Empty arenas produce no samples.
#[derive(Clone, Debug, Serialize)]
pub struct GpuTraceMetrics {
    pub prover_instance_id: u64,
    /// Number of earlier calls to this chip, including empty arenas.
    pub segment_index: u64,
    pub field_index: usize,
    pub opcode: usize,
    pub operation: &'static str,
    pub rows_used: usize,
    pub width: usize,
    pub height: usize,
    /// Bytes of preflight records submitted for host-to-device upload.
    pub record_bytes: usize,
    /// Bytes of reduction masks uploaded on this call. Zero once the cache is warm.
    pub reduction_mask_bytes: usize,
    /// Bytes in the padded column-major device matrix.
    pub trace_bytes: usize,
}

/// Enable recording and clear the process-wide samples. Call with no proof generation in flight.
pub fn reset_gpu_metrics() {
    TRACE_METRICS.lock().unwrap().clear();
    RECORD_METRICS.store(true, Ordering::Release);
}

/// Clone the samples submitted so far. The returned sizes do not imply CUDA completion.
pub fn snapshot_gpu_metrics() -> Vec<GpuTraceMetrics> {
    TRACE_METRICS.lock().unwrap().clone()
}

unsafe extern "C" fn release_upload_source<S: Send + 'static>(owner: *mut c_void) {
    // SAFETY: upload_owned transfers exactly one Box<S> to this stream callback.
    drop(unsafe { Box::from_raw(owner.cast::<S>()) });
}

/// Keep ordinary host memory alive until the stream has finished copying it. The two callers
/// supply only host allocations, so their destructors can run in CUDA's host callback.
fn upload_owned<S: Send + 'static, T>(
    source: S,
    view: impl Fn(&S) -> &[T],
    device: &GpuDeviceCtx,
) -> DeviceBuffer<T> {
    let source = Box::new(source);
    let data = view(&source);
    let mut buffer = DeviceBuffer::with_capacity_on(data.len(), device);
    let result = data.copy_to_on(&mut buffer, device);

    let owner = Box::into_raw(source).cast();
    // SAFETY: the callback receives exclusive ownership of the box. CUDA runs it after
    // the upload on this stream, and it only frees host memory. If CUDA rejects the
    // callback, keep the raw allocation alive because the copy may still reference it.
    check(unsafe { cudaLaunchHostFunc(device.stream.as_raw(), release_upload_source::<S>, owner) })
        .expect("binary-field upload host callback failed");
    result.expect("binary-field host-to-device upload failed");
    buffer
}

pub(crate) struct BinaryGpuChip {
    spec: InstructionSpec,
    width: usize,
    plan: GpuPlan,
    reduction_masks: Arc<[u64]>,
    device_masks: OnceLock<DeviceBuffer<u64>>,
    range: Arc<VariableRangeCheckerChipGPU>,
    prover_instance_id: u64,
    segment: AtomicU64,
}

impl BinaryGpuChip {
    pub(crate) fn new(
        air: &BinaryAir,
        range: Arc<VariableRangeCheckerChipGPU>,
        timestamp_bits: usize,
        prover_instance_id: u64,
    ) -> Self {
        Self {
            spec: air.gpu_spec(),
            width: <BinaryAir as BaseAir<BabyBear>>::width(air),
            plan: air.gpu_plan(timestamp_bits, range.count.len()),
            reduction_masks: air.gpu_reduction_masks().into(),
            device_masks: OnceLock::new(),
            range,
            prover_instance_id,
            segment: AtomicU64::new(0),
        }
    }
}

impl Chip<DenseRecordArena, GpuBackend> for BinaryGpuChip {
    fn generate_proving_ctx(&self, arena: DenseRecordArena) -> AirProvingContext<GpuBackend> {
        let segment_index = self.segment.fetch_add(1, Ordering::Relaxed);
        let record_bytes = arena.allocated().len();
        if record_bytes == 0 {
            return AirProvingContext::simple_no_pis(DeviceMatrix::dummy());
        }
        assert_eq!(record_bytes % size_of::<Record>(), 0);
        let rows_used = record_bytes / size_of::<Record>();
        let height = rows_used.next_power_of_two();
        let trace_bytes = height
            .checked_mul(self.width)
            .and_then(|cells| cells.checked_mul(size_of::<BabyBear>()))
            .expect("binary-field trace byte size overflow");
        let width = u32::try_from(self.width).expect("binary-field trace width exceeds u32");

        let device = &self.range.device_ctx;
        let mut reduction_mask_bytes = 0;
        let masks = if self.reduction_masks.is_empty() {
            ptr::null()
        } else {
            self.device_masks
                .get_or_init(|| {
                    reduction_mask_bytes = size_of_val(self.reduction_masks.as_ref());
                    upload_owned(self.reduction_masks.clone(), Arc::as_ref, device)
                })
                .as_ptr()
        };
        let records = upload_owned(arena, DenseRecordArena::allocated, device);
        let trace = DeviceMatrix::with_capacity_on(height, self.width, device);
        // SAFETY: the buffers are sized for the records, plan and output dimensions.
        // The launcher copies the small host plan into kernel parameters by value.
        // DeviceBuffer defers freeing on the allocating stream, which also runs the kernel
        // and the shared range checker. The checker consumes these counters as raw u32s.
        check(unsafe {
            openvm_binary_field_tracegen(
                trace.buffer().as_mut_ptr(),
                height,
                width,
                records.as_ptr(),
                rows_used,
                &self.plan,
                masks,
                self.range.count.as_mut_ptr().cast(),
                device.stream.as_raw(),
            )
        })
        .expect("binary-field CUDA trace launch failed");

        if RECORD_METRICS.load(Ordering::Acquire) {
            let opcode = self.spec.opcode.as_usize();
            TRACE_METRICS.lock().unwrap().push(GpuTraceMetrics {
                prover_instance_id: self.prover_instance_id,
                segment_index,
                field_index: (opcode - CLASS_OFFSET) / OPCODES_PER_FIELD,
                opcode,
                operation: self.spec.name(),
                rows_used,
                width: self.width,
                height,
                record_bytes,
                reduction_mask_bytes,
                trace_bytes,
            });
        }
        AirProvingContext::simple_no_pis(trace)
    }
}

/// Appends binary-field CUDA trace chips to an OpenVM GPU inventory and uses its shared GPU
/// variable range checker. OpenVM consumes and clears the combined counts after the producers.
#[derive(Clone, Copy, Default)]
pub struct BinaryGpuProverExt;

impl BinaryGpuProverExt {
    pub fn extend_prover(
        &self,
        fields: &BinaryFields,
        inventory: &mut ChipInventory<BabyBearPoseidon2Config, DenseRecordArena, GpuBackend>,
    ) -> Result<(), ChipInventoryError> {
        let range = get_inventory_range_checker(inventory);
        let timestamp_bits = inventory.timestamp_max_bits();
        let prover_instance_id = NEXT_PROVER_INSTANCE.fetch_add(1, Ordering::Relaxed);
        for _ in fields.specs(memory_limit(inventory.config())) {
            let air: &BinaryAir = inventory.next_air()?;
            inventory.add_executor_chip(BinaryGpuChip::new(
                air,
                range.clone(),
                timestamp_bits,
                prover_instance_id,
            ));
        }
        Ok(())
    }
}

/// Uses OpenVM's GPU system and RV32IM chips with binary-field CUDA trace generation.
#[derive(Clone, Copy, Default)]
pub struct BinaryGpuBuilder;

impl VmBuilder<GpuEngine> for BinaryGpuBuilder {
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
        BinaryGpuProverExt.extend_prover(&config.binary, &mut complex.inventory)?;
        Ok(complex)
    }
}
