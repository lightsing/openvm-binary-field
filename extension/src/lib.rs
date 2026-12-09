use std::fmt::Write;

use openvm_binary_field_model::{
    Operation, CLASS_OFFSET, CUSTOM_FUNCT3, CUSTOM_OPCODE, MAX_FIELDS, OPCODES_PER_FIELD,
};
use openvm_circuit::{
    arch::{
        AirInventory, AirInventoryError, AnyEnum, ChipInventory, ChipInventoryError,
        ExecutionBridge, ExecutorInventory, ExecutorInventoryBuilder, ExecutorInventoryError,
        InitFileGenerator, MatrixRecordArena, MemoryCellType, SystemConfig, VmBuilder,
        VmChipComplex, VmChipWrapper, VmCircuitConfig, VmCircuitExtension, VmExecutionConfig,
        VmExecutionExtension, VmField,
    },
    system::{memory::SharedMemoryHelper, SystemChipInventory, SystemPort},
};
use openvm_circuit_derive::{AnyEnum, Executor, MeteredExecutor, PreflightExecutor};
use openvm_instructions::{
    instruction::Instruction,
    riscv::{RV32_MEMORY_AS, RV32_REGISTER_AS},
    VmOpcode,
};
use openvm_rv32im_circuit::{Rv32ImConfig, Rv32ImConfigExecutor, Rv32ImCpuBuilder};
use openvm_rv32im_transpiler::{
    Rv32ITranspilerExtension, Rv32IoTranspilerExtension, Rv32MTranspilerExtension,
};
use openvm_sdk_config::TranspilerConfig;
use openvm_transpiler::{transpiler::Transpiler, TranspilerExtension, TranspilerOutput};
use serde::{Deserialize, Serialize};

pub use openvm_binary_field_model::{Field, DESCRIPTOR_BYTES};

use air::BinaryAir;
use execution::{InstructionSpec, POINTER_BITS};
use openvm_circuit::openvm_stark_sdk::{
    config::baby_bear_poseidon2::{BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine},
    openvm_cpu_backend::CpuBackend,
    openvm_stark_backend as stark,
    p3_baby_bear::BabyBear,
};
use stark::{p3_field::PrimeField32, EngineDeviceCtx, StarkProtocolConfig, Val};

mod air;
mod execution;
#[cfg(feature = "cuda")]
mod gpu;
#[cfg(feature = "cuda")]
mod hybrid;
#[cfg(any(test, feature = "cuda"))]
mod records;
#[cfg(feature = "cuda")]
pub use gpu::{
    reset_gpu_metrics, snapshot_gpu_metrics, BinaryGpuBuilder, BinaryGpuProverExt, GpuTraceMetrics,
};
#[cfg(feature = "cuda")]
pub use hybrid::BinaryHybridGpuProverExt as BinaryHybridProverExt;
#[cfg(feature = "cuda")]
pub use hybrid::{
    reset_hybrid_metrics, snapshot_hybrid_metrics, BinaryHybridGpuBuilder,
    BinaryHybridGpuProverExt, HybridTraceMetrics,
};

pub use execution::BinaryExecutor;

/// The indexed and validated binary fields in a VM configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "Vec<Field>", into = "Vec<Field>")]
pub struct BinaryFields(Vec<Field>);

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("at most {MAX_FIELDS} binary fields can be indexed, got {0}")]
    TooMany(usize),
    #[error("field {index}: {reason}")]
    Invalid { index: usize, reason: &'static str },
    #[error("field {0} has a duplicate canonical descriptor")]
    Duplicate(usize),
    #[error("quadratic field {0} requires its degree-64 base in the configuration")]
    MissingBase(usize),
}

impl TryFrom<Vec<Field>> for BinaryFields {
    type Error = ConfigError;

    fn try_from(fields: Vec<Field>) -> Result<Self, Self::Error> {
        if fields.len() > MAX_FIELDS {
            return Err(ConfigError::TooMany(fields.len()));
        }

        for (index, &field) in fields.iter().enumerate() {
            field
                .validate()
                .map_err(|reason| ConfigError::Invalid { index, reason })?;
            if fields[..index]
                .iter()
                .any(|field| field.descriptor() == fields[index].descriptor())
            {
                return Err(ConfigError::Duplicate(index));
            }
            if let Field::Quadratic { base_tail, .. } = field {
                if !fields.contains(&Field::poly64(base_tail)) {
                    return Err(ConfigError::MissingBase(index));
                }
            }
        }
        Ok(Self(fields))
    }
}

impl From<BinaryFields> for Vec<Field> {
    fn from(fields: BinaryFields) -> Self {
        fields.0
    }
}

impl BinaryFields {
    pub fn fields(&self) -> &[Field] {
        &self.0
    }

    fn specs(&self, limit: u32) -> impl Iterator<Item = InstructionSpec> + '_ {
        self.0
            .iter()
            .copied()
            .enumerate()
            .flat_map(move |(index, field)| {
                [Operation::Mul, Operation::Setup, Operation::MulBase]
                    .into_iter()
                    .filter(move |&operation| {
                        operation != Operation::MulBase || field.is_quadratic()
                    })
                    .map(move |operation| InstructionSpec {
                        field,
                        operation,
                        opcode: VmOpcode::from_usize(CLASS_OFFSET + operation.function(index)),
                        limit,
                    })
            })
    }
}

fn memory_limit(config: &SystemConfig) -> u32 {
    let memory = &config.memory_config;
    let heap = memory.addr_spaces[RV32_MEMORY_AS as usize];
    let registers = memory.addr_spaces[RV32_REGISTER_AS as usize];
    assert_eq!(heap.layout, MemoryCellType::U8);
    assert_eq!(registers.layout, MemoryCellType::U8);
    assert!(registers.num_cells >= 4 * 32);
    assert!((5..=POINTER_BITS).contains(&memory.pointer_max_bits));
    let limit = heap.num_cells.min(1 << memory.pointer_max_bits);
    assert!(limit >= DESCRIPTOR_BYTES && limit % 4 == 0);

    limit as u32
}

impl AnyEnum for BinaryExecutor {
    fn as_any_kind(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_kind_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Execution extension for composing binary fields with an existing VM configuration.
/// Construct this with the same system configuration used to create the AIR inventory.
pub struct BinaryExecution<'a> {
    fields: &'a BinaryFields,
    limit: u32,
}

impl<'a> BinaryExecution<'a> {
    pub fn new(fields: &'a BinaryFields, system: &SystemConfig) -> Self {
        Self {
            fields,
            limit: memory_limit(system),
        }
    }
}

impl<F: PrimeField32> VmExecutionExtension<F> for BinaryExecution<'_> {
    type Executor = BinaryExecutor;

    fn extend_execution(
        &self,
        inventory: &mut ExecutorInventoryBuilder<F, Self::Executor>,
    ) -> Result<(), ExecutorInventoryError> {
        for spec in self.fields.specs(self.limit) {
            inventory.add_executor(BinaryExecutor(spec), [spec.opcode])?;
        }
        Ok(())
    }
}

impl<SC: StarkProtocolConfig> VmCircuitExtension<SC> for BinaryFields
where
    Val<SC>: PrimeField32,
{
    fn extend_circuit(&self, inventory: &mut AirInventory<SC>) -> Result<(), AirInventoryError> {
        assert!(Val::<SC>::ORDER_U32 > 1 << (POINTER_BITS + 1));
        let SystemPort {
            execution_bus,
            program_bus,
            memory_bridge,
        } = inventory.system().port();
        let execution = ExecutionBridge::new(execution_bus, program_bus);
        let range = inventory.range_checker().bus;
        assert!(range.range_max_bits >= 8);
        for spec in self.specs(memory_limit(inventory.config())) {
            inventory.add_air(BinaryAir::new(spec, execution, memory_bridge, range));
        }
        Ok(())
    }
}

/// RV32IM and public I/O with configured native binary-field instructions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BinaryVmConfig {
    pub rv32: Rv32ImConfig,
    pub binary: BinaryFields,
}

#[derive(Clone, derive_more::From, AnyEnum, Executor, MeteredExecutor, PreflightExecutor)]
pub enum BinaryVmExecutor<F: VmField> {
    #[any_enum]
    Rv32(Rv32ImConfigExecutor<F>),
    #[any_enum]
    Binary(BinaryExecutor),
}

impl<F: VmField> VmExecutionConfig<F> for BinaryVmConfig {
    type Executor = BinaryVmExecutor<F>;

    fn create_executors(
        &self,
    ) -> Result<ExecutorInventory<Self::Executor>, ExecutorInventoryError> {
        let extension = BinaryExecution::new(&self.binary, self.as_ref());
        self.rv32.create_executors()?.extend::<F, _, _>(&extension)
    }
}

impl<SC: StarkProtocolConfig> VmCircuitConfig<SC> for BinaryVmConfig
where
    Val<SC>: VmField,
{
    fn create_airs(&self) -> Result<AirInventory<SC>, AirInventoryError> {
        let mut inventory = self.rv32.create_airs()?;
        inventory.start_new_extension();
        self.binary.extend_circuit(&mut inventory)?;
        Ok(inventory)
    }
}

impl AsRef<SystemConfig> for BinaryVmConfig {
    fn as_ref(&self) -> &SystemConfig {
        self.rv32.as_ref()
    }
}

impl AsMut<SystemConfig> for BinaryVmConfig {
    fn as_mut(&mut self) -> &mut SystemConfig {
        self.rv32.as_mut()
    }
}

impl BinaryVmConfig {
    pub fn new(fields: Vec<Field>) -> Result<Self, ConfigError> {
        Ok(Self {
            rv32: Rv32ImConfig::default(),
            binary: fields.try_into()?,
        })
    }
}

impl InitFileGenerator for BinaryVmConfig {
    fn generate_init_file_contents(&self) -> Option<String> {
        let mut contents = String::from(
            "// Generated from the binary-field VM configuration.\nopenvm_binary_field_guest::binary_field_init! {\n",
        );
        for field in self.binary.fields() {
            contents.push_str("    \"");
            for byte in field.descriptor() {
                write!(contents, "{byte:02x}").unwrap();
            }
            contents.push_str("\",\n");
        }
        contents.push_str("}\n");
        Some(contents)
    }
}

/// Transpiles only the opcodes supported by the supplied validated configuration.
#[derive(Clone)]
pub struct BinaryTranspiler(pub BinaryFields);

impl<F: PrimeField32> TranspilerExtension<F> for BinaryTranspiler {
    fn process_custom(&self, stream: &[u32]) -> Option<TranspilerOutput<F>> {
        let word = *stream.first()?;
        if word & 0x7f != u32::from(CUSTOM_OPCODE) || (word >> 12) & 7 != u32::from(CUSTOM_FUNCT3) {
            return None;
        }
        let function = (word >> 25) as usize;
        let index = function / OPCODES_PER_FIELD;
        let operation = Operation::decode(function % OPCODES_PER_FIELD)?;
        let field = *self.0.fields().get(index)?;
        let registers = [(word >> 7) & 31, (word >> 15) & 31, (word >> 20) & 31];
        if (operation == Operation::MulBase && !field.is_quadratic())
            || (operation == Operation::Setup && (registers[0] != 0 || registers[2] != 0))
        {
            return None;
        }
        let [a, b, c] = registers.map(|reg| F::from_u32(reg * 4));
        Some(TranspilerOutput::one_to_one(Instruction::new(
            VmOpcode::from_usize(CLASS_OFFSET + function),
            a,
            b,
            c,
            F::from_u32(RV32_REGISTER_AS),
            F::from_u32(RV32_MEMORY_AS),
            F::ZERO,
            F::ZERO,
        )))
    }
}

impl TranspilerConfig<BabyBear> for BinaryVmConfig {
    fn transpiler(&self) -> Transpiler<BabyBear> {
        Transpiler::default()
            .with_extension(Rv32ITranspilerExtension)
            .with_extension(Rv32MTranspilerExtension)
            .with_extension(Rv32IoTranspilerExtension)
            .with_extension(BinaryTranspiler(self.binary.clone()))
    }
}

/// CPU prover builder for the BabyBear Poseidon2 VM.
#[derive(Clone, Copy, Default)]
pub struct BinaryCpuBuilder;

impl VmBuilder<BabyBearPoseidon2CpuEngine> for BinaryCpuBuilder {
    type VmConfig = BinaryVmConfig;
    type RecordArena = MatrixRecordArena<BabyBear>;
    type SystemChipInventory = SystemChipInventory<BabyBearPoseidon2Config>;

    fn create_chip_complex(
        &self,
        config: &Self::VmConfig,
        circuit: AirInventory<BabyBearPoseidon2Config>,
        device: &EngineDeviceCtx<BabyBearPoseidon2CpuEngine>,
    ) -> Result<
        VmChipComplex<
            BabyBearPoseidon2Config,
            Self::RecordArena,
            CpuBackend<BabyBearPoseidon2Config>,
            Self::SystemChipInventory,
        >,
        ChipInventoryError,
    > {
        let mut complex = VmBuilder::<BabyBearPoseidon2CpuEngine>::create_chip_complex(
            &Rv32ImCpuBuilder,
            &config.rv32,
            circuit,
            device,
        )?;
        BinaryCpuProverExt.extend_prover(&config.binary, &mut complex.inventory)?;
        Ok(complex)
    }
}

/// Appends CPU chips after the binary-field AIRs in a composed inventory.
#[derive(Clone, Copy, Default)]
pub struct BinaryCpuProverExt;

impl BinaryCpuProverExt {
    pub fn extend_prover(
        &self,
        fields: &BinaryFields,
        inventory: &mut ChipInventory<
            BabyBearPoseidon2Config,
            MatrixRecordArena<BabyBear>,
            CpuBackend<BabyBearPoseidon2Config>,
        >,
    ) -> Result<(), ChipInventoryError> {
        let range = inventory.range_checker()?.clone();
        let memory = SharedMemoryHelper::new(range.clone(), inventory.timestamp_max_bits());
        for _ in fields.specs(memory_limit(inventory.config())) {
            let air: &BinaryAir = inventory.next_air()?;
            inventory.add_executor_chip(VmChipWrapper::new(
                air.filler(range.clone()),
                memory.clone(),
            ));
        }
        Ok(())
    }
}
