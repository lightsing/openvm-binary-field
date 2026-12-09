use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use clap::{Args, ValueEnum};
use eyre::{Result, ensure, eyre};
use openvm_sdk::StdIn;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{check_sha, sha};

const AGGREGATE128: &str = "1e2fdbe9b3d0086a60f9a93157ae78720577bfc127cdf65c3d543bbcdaeb3526";
const MANIFEST: &str = include_str!("../source-inputs.json");

#[derive(Clone, Copy, ValueEnum)]
pub enum Batch {
    #[value(name = "1")]
    One,
    #[value(name = "128")]
    Full,
}

#[derive(Args)]
pub struct Selection {
    #[arg(long)]
    pub batch: Batch,
    #[arg(long, default_value = "aggregate-native")]
    pub case: String,
}

impl Selection {
    pub fn get(&self) -> Result<Case> {
        self.batch
            .cases()?
            .into_iter()
            .find(|case| case.name == self.case)
            .ok_or_else(|| eyre!("unknown frozen case {}", self.case))
    }
}

#[derive(Deserialize)]
struct Manifest {
    baseline_files: BTreeMap<String, String>,
}

#[derive(Deserialize)]
pub struct Case {
    pub name: String,
    pub expected_commitment: Option<String>,
    pub expected_failure: bool,
    witness_bytes: Option<usize>,
    witness_sha256: Option<String>,
    input: String,
    #[serde(skip)]
    path: PathBuf,
    #[serde(skip)]
    input_sha256: String,
}

#[derive(Deserialize)]
struct Stdin {
    input: [String; 1],
}

impl Batch {
    pub fn size(self) -> usize {
        match self {
            Self::One => 1,
            Self::Full => 128,
        }
    }

    pub fn cases(self) -> Result<Vec<Case>> {
        let prefix = format!("v2-bench/results/preflight/inputs{}", self.size());
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("work/source");
        let cases_path = root.join(&prefix).join("cases.json");
        let manifest: Manifest = serde_json::from_str(MANIFEST)?;
        check_sha(
            &cases_path,
            &manifest.baseline_files[&format!("{prefix}/cases.json")],
        )?;
        let mut cases: Vec<Case> = serde_json::from_slice(&fs::read(&cases_path)?)?;
        for case in &mut cases {
            let key = format!("{prefix}/{}", case.input);
            case.input_sha256 = manifest
                .baseline_files
                .get(&key)
                .ok_or_else(|| eyre!("case {} missing source hash", case.name))?
                .clone();
            case.path = root.join(key);
        }
        if self.size() == 128 {
            let agg = cases
                .iter()
                .find(|case| case.name == "aggregate-native")
                .ok_or_else(|| eyre!("missing N128 aggregate case"))?;
            ensure!(
                agg.expected_commitment.as_deref() == Some(AGGREGATE128),
                "N128 authentication commitment changed"
            );
        }
        Ok(cases)
    }
}

impl Case {
    pub fn sha256(&self) -> Result<String> {
        sha(&self.path)
    }

    pub fn stdin(&self) -> Result<StdIn> {
        let bytes = fs::read(&self.path)?;
        ensure!(
            hex::encode(Sha256::digest(&bytes)) == self.input_sha256,
            "input hash mismatch for {}",
            self.name
        );
        let Stdin { input: [value] } = serde_json::from_slice(&bytes)?;
        let encoded = value
            .strip_prefix("0x01")
            .ok_or_else(|| eyre!("expected one byte-string stream"))?;
        let witness = hex::decode(encoded)?;
        let witness_matches = match (self.witness_bytes, self.witness_sha256.as_deref()) {
            (Some(size), Some(hash)) => {
                witness.len() == size && hex::encode(Sha256::digest(&witness)) == hash
            }
            (None, None) => self.name == "keccakf-diagnostic" && witness == b"V2KF",
            _ => false,
        };
        ensure!(
            witness_matches,
            "witness length or hash mismatch for {}",
            self.name
        );
        Ok(StdIn::from_bytes(&witness))
    }

    pub fn check_output(&self, output: &[u8]) -> Result<()> {
        ensure!(
            !self.expected_failure,
            "{} expected a guest panic",
            self.name
        );
        let expected = self
            .expected_commitment
            .as_deref()
            .ok_or_else(|| eyre!("missing expected commitment"))?;
        ensure!(
            output.len() >= 32
                && hex::encode(&output[..32]) == expected
                && output[32..].iter().all(|&value| value == 0),
            "{}: expected public commitment {expected} and zero padding, got {}",
            self.name,
            hex::encode(output)
        );
        Ok(())
    }
}
