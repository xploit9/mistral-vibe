//! Admission and status for an opted-in headless run.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::str::FromStr;

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use super::model::RunOutcome;
use super::EXPORT_FILENAME;

pub const RUN_CLAIM_FILENAME: &str = "run-claim.json";
const CLAIM_SCHEMA_VERSION: u32 = 1;
const STATUS_SCHEMA_VERSION: u32 = 1;
const EXPORT_SCHEMA_VERSION: u32 = 1;
const MAX_CLAIM_BYTES: u64 = 1024;
const MAX_EXPORT_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct RunId(String);

impl RunId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for RunId {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let mut bytes = value.bytes();
        if value.len() <= 128
            && bytes
                .next()
                .is_some_and(|byte| byte.is_ascii_alphanumeric())
            && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        {
            Ok(Self(value.to_owned()))
        } else {
            Err("run ID must start with an ASCII letter or digit and contain 1 to 128 ASCII letters, digits, dots, underscores or hyphens")
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RunClaim {
    schema_version: u32,
    run_id: String,
}

#[derive(Deserialize)]
struct ExportStatus {
    schema_version: u32,
    run_id: String,
    outcome: RunOutcome,
    exit_code: u8,
    session_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct RunStatus {
    schema_version: u32,
    run_id: String,
    #[serde(flatten)]
    state: RunState,
}

#[derive(Debug, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum RunState {
    Unsettled,
    Settled {
        outcome: RunOutcome,
        exit_code: u8,
        session_id: Option<String>,
    },
}

/// Admit one run by publishing its complete claim in the output directory.
pub fn claim_run(dir: &Path, id: &RunId) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    for name in [RUN_CLAIM_FILENAME, EXPORT_FILENAME] {
        match fs::symlink_metadata(dir.join(name)) {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "run claim or export already exists",
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }

    let claim = RunClaim {
        schema_version: CLAIM_SCHEMA_VERSION,
        run_id: id.as_str().to_owned(),
    };
    let mut staged = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut staged, &claim)?;
    staged.write_all(b"\n")?;
    staged.as_file().sync_all()?;
    staged
        .persist_noclobber(dir.join(RUN_CLAIM_FILENAME))
        .map_err(|error| error.error)?;
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}

pub(super) fn verify_run_claim(dir: &Path, id: &str) -> io::Result<()> {
    if read_run_claim(dir)?.as_str() != id {
        return Err(invalid("run claim does not match the run ID"));
    }
    Ok(())
}

/// Read the recorded outcome once an export agrees with the claim.
pub fn read_run_status(dir: &Path) -> io::Result<RunStatus> {
    let id = read_run_claim(dir)?;

    let state = match read_artifact::<ExportStatus>(&dir.join(EXPORT_FILENAME), MAX_EXPORT_BYTES)? {
        Some(export) => {
            if export.schema_version != EXPORT_SCHEMA_VERSION
                || export.run_id != id.as_str()
                || export.exit_code != export.outcome.exit_code()
            {
                return Err(invalid("run export does not match the claim or outcome"));
            }
            RunState::Settled {
                outcome: export.outcome,
                exit_code: export.exit_code,
                session_id: export.session_id,
            }
        }
        None => RunState::Unsettled,
    };
    Ok(RunStatus {
        schema_version: STATUS_SCHEMA_VERSION,
        run_id: id.0,
        state,
    })
}

fn read_run_claim(dir: &Path) -> io::Result<RunId> {
    let claim: RunClaim = read_artifact(&dir.join(RUN_CLAIM_FILENAME), MAX_CLAIM_BYTES)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "run claim is missing"))?;
    if claim.schema_version != CLAIM_SCHEMA_VERSION {
        return Err(invalid("unsupported run claim schema version"));
    }
    claim.run_id.parse().map_err(invalid)
}

fn read_artifact<T: DeserializeOwned>(path: &Path, max_bytes: u64) -> io::Result<Option<T>> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if !metadata.is_file() {
        return Err(invalid("run artifact must be a regular JSON file"));
    }
    if metadata.len() > max_bytes {
        return Err(invalid("run artifact exceeds its size limit"));
    }
    let mut data = String::new();
    File::open(path)?
        .take(max_bytes + 1)
        .read_to_string(&mut data)?;
    if data.len() as u64 > max_bytes {
        return Err(invalid("run artifact exceeds its size limit"));
    }
    if !data.trim_start().starts_with('{') {
        return Err(invalid("invalid run artifact JSON"));
    }
    serde_json::from_str(&data)
        .map(Some)
        .map_err(|_| invalid("invalid run artifact JSON"))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
