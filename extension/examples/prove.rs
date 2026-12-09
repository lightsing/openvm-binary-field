use std::path::Path;

use eyre::{ensure, Result};
use openvm_binary_field::{BinaryCpuBuilder, BinaryVmConfig, Field};
use openvm_build::GuestOptions;
use openvm_circuit::{
    arch::ContinuationVmProof,
    openvm_stark_sdk::{
        config::{app_params_with_100_bits_security, MAX_APP_LOG_STACKED_HEIGHT},
        openvm_stark_backend::p3_field::PrimeField32,
    },
};
use openvm_sdk::{
    config::{AggregationSystemParams, AppConfig},
    prover::verify_app_proof_with_expected_exe_commit,
    DefaultStarkEngine, GenericSdk, StdIn, SC,
};

fn checked_public_values(proof: &ContinuationVmProof<SC>) -> Result<Vec<u8>> {
    proof
        .user_public_values
        .public_values
        .iter()
        .map(|value| u8::try_from(value.as_canonical_u32()).map_err(Into::into))
        .collect()
}

fn run() -> Result<()> {
    let base = Field::poly64(0x1b);
    let poly = Field::poly128(0x87);
    let quad = Field::quadratic(0x1b, [1, 2, 1]);
    let mut config = BinaryVmConfig::new(vec![base, poly, quad])?;
    *config.as_mut() = config.as_ref().clone().with_public_values(64);
    let app_params = app_params_with_100_bits_security(MAX_APP_LOG_STACKED_HEIGHT);
    type Sdk = GenericSdk<DefaultStarkEngine, BinaryCpuBuilder>;
    let sdk = Sdk::new(
        AppConfig::new(config.clone(), app_params.clone()),
        AggregationSystemParams::default(),
    )?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../example-guest");
    let elf = sdk.build(
        GuestOptions::default().with_options(["--locked", "-j", "6"]),
        path,
        &None,
        None,
    )?;
    let exe = sdk.convert_to_exe(elf)?;
    for function in [0, 1, 4, 5, 8, 9, 10] {
        let opcode = 0x1000 + function;
        let count = exe
            .program
            .defined_instructions()
            .iter()
            .filter(|instruction| instruction.opcode.as_usize() == opcode)
            .count();
        ensure!(count > 0, "missing native opcode {opcode:#x} from RV32 ELF");
    }

    // Independent fixtures encoded in public-value order.
    let mut expected = Vec::new();
    expected.extend(0x4882_7ab5_5d97_6fa0u64.to_le_bytes());
    expected.extend(0x72d8_e473_5ff5_c975_278d_b126_0aa0_9c20u128.to_le_bytes());
    expected.extend(0x88a0_128f_f950_a65e_c0bf_b997_9d9d_a79eu128.to_le_bytes());
    expected.extend(0x150f_7d66_b4ae_dc81_4882_7ab5_5d97_6fa0u128.to_le_bytes());
    expected.resize(64, 0);

    let stdin = StdIn::default();
    let output = sdk.execute(exe.clone(), stdin.clone())?;
    ensure!(
        output == expected,
        "unexpected interpreter output {output:02x?}"
    );
    let (metered_output, segments) = sdk.execute_metered(exe.clone(), stdin.clone())?;
    ensure!(
        metered_output == expected && segments.len() == 1,
        "expected matching metered output and a single segment"
    );

    let (_, vk) = sdk.app_keygen();
    let mut prover = sdk.app_prover(exe.clone())?;
    let expected_commit = prover.app_exe_commit();
    let proof = prover.prove(stdin)?;
    ensure!(
        proof.per_segment.len() == 1,
        "expected one CPU proof segment"
    );
    verify_app_proof_with_expected_exe_commit::<DefaultStarkEngine>(
        &vk,
        &proof,
        Some(expected_commit),
    )?;
    ensure!(
        checked_public_values(&proof)? == expected,
        "unexpected authenticated public values"
    );

    // The same proof must fail verification against an independently committed executable.
    let mut changed_exe = (*exe).clone();
    changed_exe.init_memory.insert((2, 0x2000), 1);
    let changed_commit = sdk.app_prover(changed_exe)?.app_exe_commit();
    ensure!(
        expected_commit != changed_commit,
        "executable commitment did not change"
    );
    ensure!(
        verify_app_proof_with_expected_exe_commit::<DefaultStarkEngine>(
            &vk,
            &proof,
            Some(changed_commit),
        )
        .is_err(),
        "proof verified against another executable"
    );

    // A stale executable built with a different field-index order must fail its first setup.
    let wrong_config = BinaryVmConfig::new(vec![poly, base, quad])?;
    let wrong_config = BinaryVmConfig {
        rv32: config.rv32,
        ..wrong_config
    };
    let wrong_sdk = Sdk::new(
        AppConfig::new(wrong_config, app_params),
        AggregationSystemParams::default(),
    )?;
    let error = wrong_sdk
        .execute(exe, StdIn::default())
        .expect_err("stale setup binding");
    ensure!(
        format!("{error:?}").contains("binary-field setup descriptor mismatch"),
        "unexpected stale setup error {error:?}"
    );
    let (_, wrong_vk) = wrong_sdk.app_keygen();
    ensure!(
        verify_app_proof_with_expected_exe_commit::<DefaultStarkEngine>(
            &wrong_vk,
            &proof,
            Some(expected_commit),
        )
        .is_err(),
        "proof verified with a different field-index configuration"
    );

    println!("Verified one CPU proof for 64-bit, polynomial 128-bit, quadratic 128-bit and mixed multiplication.");
    println!("Authenticated output {output:02x?}");
    Ok(())
}

fn main() -> Result<()> {
    run()
}

#[test]
fn native_guest_cpu_proof() -> Result<()> {
    run()
}
