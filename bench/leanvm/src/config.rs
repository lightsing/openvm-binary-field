use openvm_binary_field::{
    BinaryCpuProverExt, BinaryExecution, BinaryExecutor, BinaryFields, BinaryTranspiler, Field,
};
use openvm_circuit::{
    arch::{
        AirInventory, AirInventoryError, ChipInventoryError, ExecutorInventory,
        ExecutorInventoryError, InitFileGenerator, MatrixRecordArena, SystemConfig, VmBuilder,
        VmChipComplex, VmCircuitConfig, VmCircuitExtension, VmExecutionConfig,
    },
    openvm_stark_sdk::{
        config::baby_bear_poseidon2::BabyBearPoseidon2CpuEngine, openvm_cpu_backend::CpuBackend,
        openvm_stark_backend::EngineDeviceCtx,
    },
    system::SystemChipInventory,
};
use openvm_circuit_derive::{AnyEnum, Executor, MeteredExecutor, PreflightExecutor};
use openvm_sdk::{F, SC};
use openvm_sdk_config::{SdkVmConfig, SdkVmCpuBuilder, TranspilerConfig};
use openvm_transpiler::transpiler::Transpiler;
use serde::{Deserialize, Serialize};

pub const LEAN_FIELDS: [Field; 2] = [Field::poly64(0x1b), Field::quadratic(0x1b, [1, 2, 1])];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeanVmConfig {
    pub sdk: SdkVmConfig,
    pub binary: BinaryFields,
}

impl LeanVmConfig {
    pub fn new(sdk: SdkVmConfig) -> eyre::Result<Self> {
        Ok(Self {
            sdk,
            binary: LEAN_FIELDS.to_vec().try_into()?,
        })
    }
}

impl AsRef<SystemConfig> for LeanVmConfig {
    fn as_ref(&self) -> &SystemConfig {
        self.sdk.as_ref()
    }
}

impl AsMut<SystemConfig> for LeanVmConfig {
    fn as_mut(&mut self) -> &mut SystemConfig {
        self.sdk.as_mut()
    }
}

type SdkExecutor = openvm_sdk_config::SdkVmConfigInnerExecutor<F>;

#[derive(Clone, derive_more::From, AnyEnum, Executor, MeteredExecutor, PreflightExecutor)]
pub enum LeanExecutor {
    #[any_enum]
    Sdk(SdkExecutor),
    #[any_enum]
    Binary(BinaryExecutor),
}

impl VmExecutionConfig<F> for LeanVmConfig {
    type Executor = LeanExecutor;

    fn create_executors(
        &self,
    ) -> Result<ExecutorInventory<Self::Executor>, ExecutorInventoryError> {
        self.sdk
            .create_executors()?
            .extend::<F, _, _>(&BinaryExecution::new(&self.binary, self.as_ref()))
    }
}

impl InitFileGenerator for LeanVmConfig {
    fn generate_init_file_contents(&self) -> Option<String> {
        let sdk = self.sdk.generate_init_file_contents().unwrap_or_default();
        let binary = openvm_binary_field::BinaryVmConfig::new(self.binary.fields().to_vec())
            .expect("validated binary fields")
            .generate_init_file_contents()
            .expect("binary init file contents");
        Some(format!("{sdk}\n{binary}"))
    }
}

impl VmCircuitConfig<SC> for LeanVmConfig {
    fn create_airs(&self) -> Result<AirInventory<SC>, AirInventoryError> {
        let mut airs = self.sdk.create_airs()?;
        airs.start_new_extension();
        self.binary.extend_circuit(&mut airs)?;
        Ok(airs)
    }
}

impl TranspilerConfig<F> for LeanVmConfig {
    fn transpiler(&self) -> Transpiler<F> {
        self.sdk
            .transpiler()
            .with_extension(BinaryTranspiler(self.binary.clone()))
    }
}

pub type Cpu = BabyBearPoseidon2CpuEngine;

#[derive(Clone, Copy)]
pub struct LeanCpuBuilder;

impl VmBuilder<Cpu> for LeanCpuBuilder {
    type VmConfig = LeanVmConfig;
    type RecordArena = MatrixRecordArena<F>;
    type SystemChipInventory = SystemChipInventory<SC>;

    fn create_chip_complex(
        &self,
        config: &LeanVmConfig,
        circuit: AirInventory<SC>,
        device: &EngineDeviceCtx<Cpu>,
    ) -> Result<
        VmChipComplex<SC, Self::RecordArena, CpuBackend<SC>, Self::SystemChipInventory>,
        ChipInventoryError,
    > {
        let mut complex =
            VmBuilder::<Cpu>::create_chip_complex(&SdkVmCpuBuilder, &config.sdk, circuit, device)?;
        BinaryCpuProverExt.extend_prover(&config.binary, &mut complex.inventory)?;
        Ok(complex)
    }
}

#[cfg(feature = "cuda")]
pub use gpu::{Gpu, LeanFullGpuBuilder, LeanGpuBuilder};

#[cfg(feature = "cuda")]
mod gpu {
    use openvm_binary_field::{BinaryGpuProverExt, BinaryHybridGpuProverExt};
    use openvm_circuit::{arch::DenseRecordArena, system::cuda::SystemChipInventoryGPU};
    use openvm_cuda_backend::{BabyBearPoseidon2GpuEngine, GpuBackend};
    use openvm_sdk_config::SdkVmGpuBuilder;

    use super::*;

    pub type Gpu = BabyBearPoseidon2GpuEngine;

    #[derive(Clone, Copy)]
    pub struct LeanGpuBuilder;

    impl VmBuilder<Gpu> for LeanGpuBuilder {
        type VmConfig = LeanVmConfig;
        type RecordArena = DenseRecordArena;
        type SystemChipInventory = SystemChipInventoryGPU;

        fn create_chip_complex(
            &self,
            config: &LeanVmConfig,
            circuit: AirInventory<SC>,
            device: &EngineDeviceCtx<Gpu>,
        ) -> Result<
            VmChipComplex<SC, DenseRecordArena, GpuBackend, SystemChipInventoryGPU>,
            ChipInventoryError,
        > {
            let mut complex = VmBuilder::<Gpu>::create_chip_complex(
                &SdkVmGpuBuilder,
                &config.sdk,
                circuit,
                device,
            )?;
            BinaryHybridGpuProverExt.extend_prover(&config.binary, &mut complex.inventory)?;
            Ok(complex)
        }
    }

    #[derive(Clone, Copy)]
    pub struct LeanFullGpuBuilder;

    impl VmBuilder<Gpu> for LeanFullGpuBuilder {
        type VmConfig = LeanVmConfig;
        type RecordArena = DenseRecordArena;
        type SystemChipInventory = SystemChipInventoryGPU;

        fn create_chip_complex(
            &self,
            config: &LeanVmConfig,
            circuit: AirInventory<SC>,
            device: &EngineDeviceCtx<Gpu>,
        ) -> Result<
            VmChipComplex<SC, DenseRecordArena, GpuBackend, SystemChipInventoryGPU>,
            ChipInventoryError,
        > {
            let mut complex = VmBuilder::<Gpu>::create_chip_complex(
                &SdkVmGpuBuilder,
                &config.sdk,
                circuit,
                device,
            )?;
            BinaryGpuProverExt.extend_prover(&config.binary, &mut complex.inventory)?;
            Ok(complex)
        }
    }
}
