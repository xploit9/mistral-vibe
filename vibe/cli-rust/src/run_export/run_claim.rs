//! Admission and status for an opted-in headless run.

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::str::FromStr;

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use super::model::RunOutcome;
use super::EXPORT_FILENAME;
use crate::platform::{current_process_start_time, process_start_time};
use crate::utils::local_file::read_regular;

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
    #[serde(default)]
    pid: Option<u32>,
    #[serde(default)]
    process_start_time: Option<u64>,
}

impl RunClaim {
    fn owner(&self) -> io::Result<Option<(u32, u64)>> {
        match (self.pid, self.process_start_time) {
            (None, None) => Ok(None),
            (Some(pid), Some(start_time)) if pid != 0 => Ok(Some((pid, start_time))),
            _ => Err(invalid("run claim has an invalid process identity")),
        }
    }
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
    Abandoned,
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
        super::require_absent(dir, name)?;
    }

    let process_start_time = current_process_start_time().ok();
    let claim = RunClaim {
        schema_version: CLAIM_SCHEMA_VERSION,
        run_id: id.as_str().to_owned(),
        pid: process_start_time.map(|_| std::process::id()),
        process_start_time,
    };
    let mut staged = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut staged, &claim)?;
    staged.write_all(b"\n")?;
    staged.as_file().sync_all()?;
    staged
        .persist_noclobber(dir.join(RUN_CLAIM_FILENAME))
        .map_err(|error| error.error)?;
    #[cfg(unix)]
    fs::File::open(dir)?.sync_all()?;
    Ok(())
}

pub(super) fn verify_run_claim(dir: &Path, id: &str) -> io::Result<()> {
    if read_run_claim(dir)?.0.as_str() != id {
        return Err(invalid("run claim does not match the run ID"));
    }
    Ok(())
}

/// Read the recorded outcome once an export agrees with the claim.
pub fn read_run_status(dir: &Path) -> io::Result<RunStatus> {
    let (id, owner) = read_run_claim(dir)?;
    let alive = match owner {
        Some((pid, start_time)) => match process_start_time(pid) {
            Ok(Some(current)) if current == start_time => Some(true),
            Ok(_) => Some(false),
            Err(_) => None,
        },
        None => None,
    };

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
        None => match alive {
            Some(false) => RunState::Abandoned,
            _ => RunState::Unsettled,
        },
    };
    Ok(RunStatus {
        schema_version: STATUS_SCHEMA_VERSION,
        run_id: id.0,
        state,
    })
}

fn read_run_claim(dir: &Path) -> io::Result<(RunId, Option<(u32, u64)>)> {
    let claim: RunClaim = read_artifact(&dir.join(RUN_CLAIM_FILENAME), MAX_CLAIM_BYTES)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "run claim is missing"))?;
    if claim.schema_version != CLAIM_SCHEMA_VERSION {
        return Err(invalid("unsupported run claim schema version"));
    }
    let owner = claim.owner()?;
    let id = claim.run_id.parse().map_err(invalid)?;
    Ok((id, owner))
}

fn read_artifact<T: DeserializeOwned>(path: &Path, max_bytes: u64) -> io::Result<Option<T>> {
    let data = match read_regular(path, max_bytes, false) {
        Ok(data) => data,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) if error.kind() == io::ErrorKind::InvalidData => {
            return Err(invalid("run artifact must be a regular JSON file"));
        }
        Err(error) if error.kind() == io::ErrorKind::InvalidInput => {
            return Err(invalid("run artifact exceeds its size limit"));
        }
        Err(error) => return Err(error),
    };
    let data = String::from_utf8(data).map_err(|_| invalid("invalid run artifact JSON"))?;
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
