mod config;
mod gpu_model_meter;
mod input;
mod measure;

use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use config::{Cpu, LeanCpuBuilder, LeanVmConfig};
use eyre::{Result, ensure};
use openvm_circuit::{
    arch::{
        Executor, MeteredExecutor, PreflightExecutor, SystemConfig, VmBuilder, VmExecutionConfig,
        VmExecutor, instructions::exe::VmExe,
    },
    openvm_stark_sdk::{
        config::{
            MAX_APP_LOG_STACKED_HEIGHT, app_params_with_100_bits_security,
            baby_bear_poseidon2::Digest as ExeCommit,
        },
        openvm_stark_backend::{StarkEngine, p3_field::PrimeField32},
    },
    system::memory::merkle::public_values::extract_public_values,
};
use openvm_sdk::{
    F, SC,
    config::AppConfig,
    fs::{read_object_from_file, write_object_to_file},
    keygen::{AppProvingKey, AppVerifyingKey},
    prover::{AppProver, verify_app_proof_with_expected_exe_commit, vm::new_local_prover},
};
use openvm_sdk_config::{SdkVmConfig, SdkVmCpuBuilder, TranspilerConfig};
use openvm_transpiler::{FromElf, elf::Elf, openvm_platform::memory::MEM_SIZE};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::json;
use sha2::{Digest, Sha256};

const REV: &str = "15a7ab6baed03d75050dbef2bbad4b4e98fb8dba";
const THREADS: usize = 6;
const LIMIT: usize = 2 << 30;
const BASELINE_RECEIPT_SHA: &str =
    "2dd139810f69600c89284b7ff55eb252dd2b5a7c85363125f87b9f12219b1e50";

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Transpile the native guest, generate app-only keys, and freeze its executable commitment.
    Prepare {
        #[arg(long)]
        elf: PathBuf,
        #[arg(long)]
        baseline_pk: PathBuf,
        #[arg(long)]
        baseline_expected_exe: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Execute every frozen positive and negative case in the specified corpus.
    Preflight {
        #[command(flatten)]
        app: AppFiles,
        #[arg(long)]
        batch: input::Batch,
        #[arg(long)]
        out: PathBuf,
    },
    /// Execute one frozen input with cost and segmentation meters.
    Meter {
        #[command(flatten)]
        app: AppFiles,
        #[command(flatten)]
        case: input::Selection,
        #[arg(long)]
        out: PathBuf,
    },
    /// Replay CUDA's segmentation model on the CPU and validate it against a CUDA timing file.
    GpuModelMeter {
        #[command(flatten)]
        app: AppFiles,
        #[command(flatten)]
        case: input::Selection,
        #[arg(long)]
        reference_timing: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Prove and verify a frozen input and save raw timing and proof artifacts.
    Prove {
        #[command(flatten)]
        app: AppFiles,
        #[command(flatten)]
        case: input::Selection,
        #[arg(long, default_value = "cpu")]
        device: Device,
        /// CUDA trace-generation backend for the binary-field chips.
        #[arg(long, value_enum, default_value = "hybrid")]
        binary_backend: BinaryBackend,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Baseline,
    Binary,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Device {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
}

#[derive(Clone, Copy, Debug, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
enum BinaryBackend {
    Hybrid,
    FullGpu,
}

#[derive(Args)]
struct AppFiles {
    #[arg(long)]
    kind: Kind,
    #[arg(long)]
    pk: PathBuf,
    #[arg(long)]
    vk: PathBuf,
    #[arg(long)]
    exe: PathBuf,
    #[arg(long)]
    expected_exe: PathBuf,
}

#[derive(Deserialize, PartialEq, Serialize)]
struct FrozenExe {
    schema: String,
    openvm_rev: String,
    app_exe_commit: ExeCommit,
    app_pk_sha256: String,
    app_vk_sha256: String,
    exe_sha256: String,
}

fn check_sha(path: &Path, expected: &str) -> Result<()> {
    let actual = sha(path)?;
    ensure!(
        actual == expected,
        "SHA-256 mismatch for {}: expected {expected}, got {actual}",
        path.display()
    );
    Ok(())
}

fn frozen(path: &Path, kind: Kind) -> Result<FrozenExe> {
    if kind == Kind::Baseline {
        check_sha(path, BASELINE_RECEIPT_SHA)?;
    }
    let receipt: FrozenExe = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(
        receipt.openvm_rev == REV && receipt.schema == "openvm-v2-app-exe-only/v1",
        "unexpected executable receipt schema or revision"
    );
    Ok(receipt)
}

impl AppFiles {
    fn load<C>(&self) -> Result<(AppProvingKey<C>, AppVerifyingKey, Arc<VmExe<F>>, FrozenExe)>
    where
        C: Clone
            + AsRef<SystemConfig>
            + AsMut<SystemConfig>
            + openvm_circuit::arch::VmCircuitConfig<SC>
            + DeserializeOwned,
    {
        let receipt = frozen(&self.expected_exe, self.kind)?;
        check_sha(&self.pk, &receipt.app_pk_sha256)?;
        check_sha(&self.vk, &receipt.app_vk_sha256)?;
        check_sha(&self.exe, &receipt.exe_sha256)?;
        let mut pk: AppProvingKey<C> = read_object_from_file(&self.pk)?;
        let vk: AppVerifyingKey = read_object_from_file(&self.vk)?;
        ensure!(
            serde_json::to_value(pk.get_app_vk())? == serde_json::to_value(&vk)?,
            "app.pk does not match known app.vk"
        );
        check_params(&pk)?;
        Arc::get_mut(&mut pk.app_vm_pk)
            .unwrap()
            .vm_config
            .as_mut()
            .set_segmentation_max_memory(LIMIT);
        Ok((pk, vk, Arc::new(read_object_from_file(&self.exe)?), receipt))
    }
}

fn check_params<C>(key: &AppProvingKey<C>) -> Result<()> {
    let expected = app_params_with_100_bits_security(MAX_APP_LOG_STACKED_HEIGHT);
    ensure!(
        serde_json::to_value(key.app_vm_pk.get_params())? == serde_json::to_value(expected)?,
        "expected default 100-bit App parameters"
    );
    Ok(())
}

fn sha(path: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    io::copy(&mut fs::File::open(path)?, &mut digest)?;
    Ok(hex::encode(digest.finalize()))
}

fn write_json(path: &Path, data: &impl Serialize) -> Result<()> {
    let mut output = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut output, data)?;
    output.write_all(b"\n")?;
    Ok(())
}

fn prepare(elf: &Path, baseline_pk: &Path, baseline_expected_exe: &Path, out: &Path) -> Result<()> {
    let baseline = frozen(baseline_expected_exe, Kind::Baseline)?;
    check_sha(baseline_pk, &baseline.app_pk_sha256)?;
    let original: AppProvingKey<SdkVmConfig> = read_object_from_file(baseline_pk)?;
    check_params(&original)?;
    let config = LeanVmConfig::new(original.vm_config().clone())?;
    let elf_hash = sha(elf)?;
    let elf = Elf::decode(&fs::read(elf)?, MEM_SIZE as u32)?;
    let exe = Arc::new(VmExe::from_elf(elf, config.transpiler())?);
    let slots = measure::binary_slots();
    let static_counts = slots
        .iter()
        .map(|(_, opcode)| {
            exe.program
                .defined_instructions()
                .iter()
                .filter(|instruction| instruction.opcode.as_usize() == *opcode)
                .count()
        })
        .collect::<Vec<_>>();
    ensure!(
        static_counts.iter().all(|&count| count > 0),
        "native binary-field opcode missing from transpiled guest: {static_counts:?}"
    );
    let pk = AppProvingKey::keygen(AppConfig::new(config, original.app_vm_pk.get_params()))?;
    let vk = pk.get_app_vk();
    let app = AppProver::<Cpu, _>::new(LeanCpuBuilder, &pk.app_vm_pk, exe.clone())?;
    let app_exe_commit = app.app_exe_commit();

    fs::create_dir(out)?;
    let pk_path = out.join("app.pk");
    let vk_path = out.join("app.vk");
    let exe_path = out.join("guest.vmexe");
    write_object_to_file(&pk_path, &pk)?;
    write_object_to_file(&vk_path, &vk)?;
    write_object_to_file(&exe_path, exe.as_ref())?;
    let receipt = FrozenExe {
        schema: "openvm-v2-app-exe-only/v1".into(),
        openvm_rev: REV.into(),
        app_exe_commit,
        app_pk_sha256: sha(&pk_path)?,
        app_vk_sha256: sha(&vk_path)?,
        exe_sha256: sha(&exe_path)?,
    };
    write_json(&out.join("expected-exe.json"), &receipt)?;
    write_json(
        &out.join("preparation.json"),
        &json!({
            "openvm_rev": REV, "guest_elf_sha256": elf_hash, "app_config": pk.app_config(),
            "parent_app_pk_sha256": baseline.app_pk_sha256, "static_binary_opcodes": slots.into_iter().zip(static_counts).collect::<Vec<_>>(),
        }),
    )
}

fn preflight<C>(app: AppFiles, batch: input::Batch, out: &Path) -> Result<()>
where
    C: Clone
        + VmExecutionConfig<F>
        + openvm_circuit::arch::VmCircuitConfig<SC>
        + AsRef<SystemConfig>
        + AsMut<SystemConfig>
        + DeserializeOwned,
    C::Executor: Executor<F>,
{
    use openvm_circuit::arch::ExecutionError;
    let (pk, _, exe, receipt) = app.load::<C>()?;
    let executor = VmExecutor::new(pk.vm_config().clone())?;
    let interpreter = executor.instance(&exe)?;
    let mut rows = Vec::new();
    fs::create_dir(out)?;
    for case in batch.cases()? {
        let start = Instant::now();
        let result = interpreter.execute(case.stdin()?, None);
        let outcome = match result {
            Ok(state) => {
                let actual = extract_public_values(pk.num_public_values(), &state.memory.memory);
                case.check_output(&actual)?;
                json!({"status": "success", "output": hex::encode(actual)})
            }
            Err(ExecutionError::FailedWithExitCode(1)) if case.expected_failure => {
                json!({"status": "guest_panic", "exit_code": 1})
            }
            Err(error) => return Err(eyre::eyre!("{}: {error}", case.name)),
        };
        let row = json!({"name": case.name, "input_sha256": case.sha256()?, "wall_ns": measure::ns(start), "result": outcome});
        write_json(&out.join(format!("{}.json", case.name)), &row)?;
        rows.push(row);
    }
    write_json(
        &out.join("completed.json"),
        &json!({
            "kind": app.kind, "batch": batch.size(), "checked": rows.len(), "all_passed": true,
            "openvm_rev": REV, "exe_sha256": receipt.exe_sha256, "cases": rows,
        }),
    )
}

fn meter<B>(builder: B, app: AppFiles, selection: input::Selection, out: &Path) -> Result<()>
where
    B: VmBuilder<Cpu>,
    B::VmConfig: AsMut<SystemConfig>,
    <B::VmConfig as VmExecutionConfig<F>>::Executor: Executor<F> + MeteredExecutor<F>,
{
    let (pk, _, exe, receipt) = app.load::<B::VmConfig>()?;
    let case = selection.get()?;
    let report = measure::meter(builder, &pk, exe, &case, app.kind)?;
    write_json(
        out,
        &json!({
            "batch": selection.batch.size(), "case": case.name, "input_sha256": case.sha256()?,
            "kind": app.kind, "openvm_rev": REV, "exe_sha256": receipt.exe_sha256,
            "threads": THREADS, "segment_max_memory_bytes": LIMIT, "execution": report,
        }),
    )
}

fn prove<E, B>(
    builder: B,
    device: Device,
    binary_backend: Option<BinaryBackend>,
    app: AppFiles,
    selection: input::Selection,
    out: &Path,
) -> Result<()>
where
    E: StarkEngine<SC = SC>,
    B: VmBuilder<E>,
    B::VmConfig: AsMut<SystemConfig>,
    <B::VmConfig as VmExecutionConfig<F>>::Executor:
        Executor<F> + MeteredExecutor<F> + PreflightExecutor<F, B::RecordArena>,
{
    let run_start = Instant::now();
    let (pk, vk, exe, receipt) = app.load::<B::VmConfig>()?;
    let case = selection.get()?;
    let input_sha256 = case.sha256()?;
    let input = case.stdin()?;
    ensure!(
        !case.expected_failure,
        "proof input must have an expected public output"
    );
    fs::create_dir(out)?;
    let load_ns = measure::ns(run_start);

    let setup_start = Instant::now();
    let mut instance = new_local_prover(builder, &pk.app_vm_pk, exe)?;
    measure::sync(device)?;
    let setup_ns = measure::ns(setup_start);
    let (proof, timings) = measure::prove(
        &mut instance,
        input,
        device,
        app.kind,
        #[cfg(feature = "cuda")]
        binary_backend,
    )?;
    let verify_start = Instant::now();
    verify_app_proof_with_expected_exe_commit::<Cpu>(&vk, &proof, Some(receipt.app_exe_commit))?;
    let output: Vec<u8> = proof
        .user_public_values
        .public_values
        .iter()
        .map(|value| u8::try_from(value.as_canonical_u32()))
        .collect::<std::result::Result<_, _>>()?;
    case.check_output(&output)?;
    let verify_ns = measure::ns(verify_start);

    let save_start = Instant::now();
    let proof_path = out.join("proof.bin");
    write_object_to_file(&proof_path, &proof)?;
    let proof_sha256 = sha(&proof_path)?;
    let save_and_hash_ns = measure::ns(save_start);
    let mut report = json!({
        "openvm_rev": REV, "device": device, "kind": app.kind,
        "batch": selection.batch.size(), "case": case.name, "input_sha256": input_sha256,
        "threads": THREADS, "segment_max_memory_bytes": LIMIT, "app_security_bits": 100,
        "known_executable": receipt, "expected_exe_receipt_sha256": sha(&app.expected_exe)?,
        "verified": true, "expected_public_values": case.expected_commitment, "actual_public_values": hex::encode(output),
        "proof_sha256": proof_sha256, "proof_bytes": fs::metadata(proof_path)?.len(),
        "artifact_and_input_load_ns": load_ns, "prover_setup_ns": setup_ns, "execution_and_proving": timings,
        "cpu_verify_and_bind_ns": verify_ns, "proof_save_and_hash_ns": save_and_hash_ns,
        "runner_wall_through_proof_save_ns": measure::ns(run_start),
        "runner_sha256": sha(&std::env::current_exe()?)?,
    });
    if let Some(backend) = binary_backend {
        report["binary_backend"] = json!(backend);
    }
    write_json(&out.join("timing.json"), &report)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build_global()?;
    match cli.command {
        Command::Prepare {
            elf,
            baseline_pk,
            baseline_expected_exe,
            out,
        } => prepare(&elf, &baseline_pk, &baseline_expected_exe, &out),
        Command::Preflight { app, batch, out } => match app.kind {
            Kind::Baseline => preflight::<SdkVmConfig>(app, batch, &out),
            Kind::Binary => preflight::<LeanVmConfig>(app, batch, &out),
        },
        Command::Meter { app, case, out } => match app.kind {
            Kind::Baseline => meter(SdkVmCpuBuilder, app, case, &out),
            Kind::Binary => meter(LeanCpuBuilder, app, case, &out),
        },
        Command::GpuModelMeter {
            app,
            case,
            reference_timing,
            out,
        } => gpu_model_meter::run(app, case, &reference_timing, &out),
        Command::Prove {
            app,
            case,
            device,
            binary_backend,
            out,
        } => match (device, app.kind, binary_backend) {
            (Device::Cpu, Kind::Baseline, BinaryBackend::Hybrid) => {
                prove::<Cpu, _>(SdkVmCpuBuilder, device, None, app, case, &out)
            }
            (Device::Cpu, Kind::Binary, BinaryBackend::Hybrid) => {
                prove::<Cpu, _>(LeanCpuBuilder, device, None, app, case, &out)
            }
            #[cfg(feature = "cuda")]
            (Device::Cuda, Kind::Baseline, BinaryBackend::Hybrid) => prove::<config::Gpu, _>(
                openvm_sdk_config::SdkVmGpuBuilder,
                device,
                None,
                app,
                case,
                &out,
            ),
            #[cfg(feature = "cuda")]
            (Device::Cuda, Kind::Binary, BinaryBackend::Hybrid) => prove::<config::Gpu, _>(
                config::LeanGpuBuilder,
                device,
                Some(binary_backend),
                app,
                case,
                &out,
            ),
            #[cfg(feature = "cuda")]
            (Device::Cuda, Kind::Binary, BinaryBackend::FullGpu) => prove::<config::Gpu, _>(
                config::LeanFullGpuBuilder,
                device,
                Some(binary_backend),
                app,
                case,
                &out,
            ),
            (_, _, BinaryBackend::FullGpu) => {
                eyre::bail!("--binary-backend full-gpu requires --device cuda and --kind binary")
            }
        },
    }
}
