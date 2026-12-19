//! Read caller-supplied verification claims and compare their checked workspace.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::Deserialize;
use sha2::{Digest, Sha256};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

use super::model::{VerificationFreshness, VerificationReceipt};

const MAX_RECEIPT_BYTES: u64 = 64 * 1024;
pub(super) const MAX_RECEIPTS: usize = 128;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReceiptClaim {
    gate_id: String,
    #[serde(deserialize_with = "Option::deserialize")]
    exit_status: Option<i32>,
    command_definition_digest: String,
    checked_tree_fingerprint: String,
    checked_at: String,
}

impl ReceiptClaim {
    fn valid(&self) -> bool {
        valid_gate_id(&self.gate_id)
            && valid_digest(&self.command_definition_digest)
            && valid_digest(&self.checked_tree_fingerprint)
            && OffsetDateTime::parse(&self.checked_at, &Rfc3339).is_ok()
    }

    fn receipt(self, current: Option<&str>) -> VerificationReceipt {
        let freshness = match current {
            Some(current) if current == self.checked_tree_fingerprint => {
                VerificationFreshness::Matches
            }
            Some(_) => VerificationFreshness::Stale,
            None => VerificationFreshness::Unknown,
        };
        VerificationReceipt {
            gate_id: self.gate_id,
            exit_status: self.exit_status,
            command_definition_digest: self.command_definition_digest,
            checked_tree_fingerprint: self.checked_tree_fingerprint,
            checked_at: self.checked_at,
            freshness,
        }
    }
}

pub(super) fn valid_gate_id(value: &str) -> bool {
    let id = value.as_bytes();
    id.len() <= 128
        && id.first().is_some_and(u8::is_ascii_alphanumeric)
        && id
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(b))
}

pub(super) fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

/// Load claims from a regular JSON file. Never interpret a claim as a command.
pub fn read_verification_receipts(
    path: &Path,
    cwd: Option<&Path>,
) -> io::Result<Vec<VerificationReceipt>> {
    if !fs::metadata(path)?.is_file() {
        return Err(invalid("verification receipts require a regular JSON file"));
    }
    let data = match crate::utils::local_file::read_regular(path, MAX_RECEIPT_BYTES, true) {
        Ok(data) => data,
        Err(error) if error.kind() == io::ErrorKind::InvalidData => {
            return Err(invalid("verification receipts require a regular JSON file"));
        }
        Err(error) if error.kind() == io::ErrorKind::InvalidInput => {
            return Err(invalid("verification receipts exceed 64 KiB"));
        }
        Err(error) => return Err(error),
    };
    let claims: Vec<ReceiptClaim> =
        serde_json::from_slice(&data).map_err(|_| invalid("invalid verification receipt JSON"))?;
    if claims.len() > MAX_RECEIPTS || claims.iter().any(|claim| !claim.valid()) {
        return Err(invalid("invalid verification receipt fields or count"));
    }
    if claims.is_empty() {
        return Ok(Vec::new());
    }
    let current = cwd.and_then(|cwd| match verification_tree_fingerprint(cwd) {
        Ok(fingerprint) => Some(fingerprint),
        Err(error) => {
            eprintln!("Warning: verification worktree fingerprint could not be read: {error}");
            None
        }
    });
    Ok(claims
        .into_iter()
        .map(|claim| claim.receipt(current.as_deref()))
        .collect())
}

/// Hash live Git worktree contents, including nonignored untracked files and tracked deletions.
pub fn verification_tree_fingerprint(cwd: &Path) -> io::Result<String> {
    let root = git(cwd, &["rev-parse", "--show-toplevel"])?;
    let root = PathBuf::from(utf8(&root)?.trim_end_matches(['\r', '\n'])).canonicalize()?;
    let listed = git(
        &root,
        &[
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ],
    )?;
    let files: BTreeSet<&str> = utf8(&listed)?
        .split('\0')
        .filter(|path| !path.is_empty())
        .collect();
    let mut tree = Sha256::new();
    tree.update(b"vibe-worktree-v1\0");
    for rel in files {
        let path = root.join(rel);
        field(&mut tree, rel.as_bytes());
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                tree.update(b"d");
                continue;
            }
            Err(err) => return Err(err),
        };
        if !path
            .parent()
            .is_some_and(|parent| parent.canonicalize().is_ok_and(|actual| actual == parent))
        {
            return Err(invalid("worktree contains a redirected parent"));
        }
        if metadata.is_symlink() {
            tree.update(b"l");
            let target = fs::read_link(path)?;
            let target = target
                .to_str()
                .ok_or_else(|| invalid("non-UTF-8 symlink target"))?;
            field(&mut tree, target.as_bytes());
        } else if metadata.is_file() {
            tree.update(b"f");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                tree.update([u8::from(metadata.permissions().mode() & 0o111 != 0)]);
            }
            #[cfg(not(unix))]
            tree.update([0]);
            let mut reader = File::open(path)?;
            let mut hash = Sha256::new();
            let mut buffer = [0; 32 * 1024];
            loop {
                let len = reader.read(&mut buffer)?;
                if len == 0 {
                    break;
                }
                hash.update(&buffer[..len]);
            }
            tree.update(hash.finalize());
        } else {
            return Err(invalid("unsupported worktree entry"));
        }
    }
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in tree.finalize() {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn field(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_be_bytes());
    hash.update(bytes);
}

fn git(cwd: &Path, args: &[&str]) -> io::Result<Vec<u8>> {
    let mut command = Command::new("git");
    command
        .current_dir(cwd)
        .args(["-c", "core.fsmonitor="])
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    crate::child_env::strip_std_command(&mut command);
    let output = crate::job_control::spawn(&mut command)?.wait_with_output()?;
    if !output.status.success() {
        return Err(invalid("failed to enumerate the Git worktree"));
    }
    Ok(output.stdout)
}

fn utf8(data: &[u8]) -> io::Result<&str> {
    std::str::from_utf8(data).map_err(|_| invalid("non-UTF-8 worktree path"))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests;
