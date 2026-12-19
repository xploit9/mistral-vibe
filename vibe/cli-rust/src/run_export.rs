//! How a headless run ended, and the export that records it.
//! The JSON contract is the app server's `vibe/app_server/run_export.py`.
//!
//! The models live in `model`, the export file and journal copies in
//! `journal`, the subagents' entries in `subagents`, and the config redaction
//! in `redact`; this module is the public facade.

use std::fs;
use std::io;
use std::path::Path;

mod journal;
mod model;
mod receipts;
mod redact;
mod run_claim;
mod subagents;
mod verification_policy;

pub use journal::{
    check_export_destination, copy_journal, copy_subagent_journals, write_run_export,
};
pub use model::{
    turn_stop_from_turn, ApprovalPolicy, ApprovalProvenance, ApprovalSource, RunError, RunExport,
    RunLimits, RunOutcome, RunReport, RunResult, RunSubagent, RunSubagentStatus, RunUsage,
    RunWarning, StructuredResult, SubagentReport, TurnStop, VerificationFreshness,
    VerificationReceipt,
};
pub use receipts::{read_verification_receipts, verification_tree_fingerprint};
pub use redact::redact_config;
pub use run_claim::{claim_run, read_run_status, RunId, RunStatus, RUN_CLAIM_FILENAME};
pub use subagents::export_subagents;
pub use verification_policy::{
    evaluate_verification, validate_verification_requirements, VerificationCheck,
    VerificationRequirement, VerificationStatus,
};

pub const EXPORT_FILENAME: &str = "export.json";
pub const JOURNAL_DIRNAME: &str = "session";
/// Where each subagent's journal goes, under its session id.
pub const SUBAGENTS_DIRNAME: &str = "subagents";
/// The session writer's metadata file, whose config snapshot holds the
/// unredacted effective config.
pub const METADATA_FILENAME: &str = "meta.json";

pub(super) fn require_absent(dir: &Path, name: &str) -> io::Result<()> {
    match fs::symlink_metadata(dir.join(name)) {
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "run claim or export already exists",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}
