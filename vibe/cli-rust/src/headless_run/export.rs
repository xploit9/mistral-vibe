//! Evaluate the final verification policy and publish the run's report.

use std::path::PathBuf;

use super::{iso_now, HeadlessRun};
use crate::headless_output::{emit_lifecycle, LifecycleEvent};
use crate::run_export::{
    check_export_destination, copy_journal, evaluate_verification, export_subagents,
    read_verification_receipts, write_run_export, RunError, RunExport, RunId, RunOutcome,
    RunReport, RunWarning, VerificationCheck, VerificationReceipt,
};

#[derive(Default)]
struct Verification {
    receipts: Option<Vec<VerificationReceipt>>,
    checks: Option<Vec<VerificationCheck>>,
}

impl HeadlessRun {
    pub fn finish(&self, mut report: RunReport) -> u8 {
        let verification = self.verification(&mut report);
        let export_first = self.run_id.is_some()
            || self.has_output_schema
            || !self.verification_requirements.is_empty();
        if export_first {
            if let Err(error) = self.publish(&report, &verification) {
                eprintln!("Error: {error}");
                report.result.outcome = RunOutcome::InfrastructureFailure;
            }
        }

        let result = &mut report.result;
        let event = LifecycleEvent::RunFinished {
            session_id: result.session_id.as_deref(),
            outcome: result.outcome,
            stop_reason: result.stop_reason,
            exit_code: result.outcome.exit_code(),
        };
        if let Err(error) = emit_lifecycle(&self.output, event) {
            let message = format!("write headless lifecycle event: {error}");
            eprintln!("Error: {message}");
            // Once published, the export is authoritative for supervised runs.
            if !export_first && result.outcome == RunOutcome::Finished {
                result.outcome = RunOutcome::InfrastructureFailure;
                result.error = Some(RunError {
                    message,
                    code: None,
                });
            }
        }
        if !export_first {
            if let Err(error) = self.publish(&report, &verification) {
                eprintln!("Error: {error}");
            }
        }
        report.result.outcome.exit_code()
    }

    /// Publish the report produced by the run server.
    pub fn export(&self, report: &RunReport) -> Result<Option<PathBuf>, String> {
        self.publish(report, &Verification::default())
    }

    fn verification(&self, report: &mut RunReport) -> Verification {
        let (Some(path), Some(_)) = (&self.verification_receipts, &self.output_dir) else {
            return Verification::default();
        };
        let workspace = report
            .workspace_dir
            .as_deref()
            .filter(|_| self.local_workspace);
        let receipts = match read_verification_receipts(path, workspace) {
            Ok(receipts) => Some(receipts),
            Err(error) => {
                let message = format!("verification receipts could not be read: {}", error.kind());
                eprintln!("Warning: {message}");
                report
                    .result
                    .warnings
                    .get_or_insert_with(Vec::new)
                    .push(RunWarning {
                        message,
                        source: None,
                    });
                None
            }
        };
        let checks = evaluate_verification(&self.verification_requirements, receipts.as_deref());
        if report.result.outcome == RunOutcome::Finished
            && checks.iter().any(|check| !check.passed())
        {
            let message = "required verification did not pass";
            eprintln!("Error: {message}");
            report.result.outcome = RunOutcome::VerificationFailed;
            report.result.error = Some(RunError {
                message: message.to_owned(),
                code: Some("verification_failed".to_owned()),
            });
        }
        Verification {
            receipts,
            checks: (!checks.is_empty()).then_some(checks),
        }
    }

    fn publish(
        &self,
        report: &RunReport,
        verification: &Verification,
    ) -> Result<Option<PathBuf>, String> {
        let Some(dir) = self.output_dir.as_deref() else {
            return Ok(None);
        };
        let run_id = self.run_id.as_ref().map(RunId::as_str);
        check_export_destination(dir, run_id).map_err(export_error)?;
        let journal_dir = report
            .session_dir
            .as_ref()
            .filter(|path| path.is_dir())
            .and_then(|sd| match copy_journal(sd, dir) {
                Ok(name) => Some(name),
                Err(error) => {
                    tracing::warn!("Could not copy the session journal: {error}");
                    None
                }
            });

        let export = RunExport {
            result: report.result.clone(),
            schema_version: 1,
            vibe_version: env!("CARGO_PKG_VERSION").to_owned(),
            journal_dir,
            started_at: self.started_at.clone(),
            ended_at: iso_now(),
            limits: self.stop.limits().clone(),
            exit_code: report.result.outcome.exit_code(),
            subagents: export_subagents(dir, &report.subagents),
            verification_receipts: verification.receipts.clone(),
            approval_provenance: report.approval_provenance.clone(),
            run_id: run_id.map(str::to_owned),
            verification: verification.checks.clone(),
            structured_result: report.structured_result.clone(),
        };
        write_run_export(dir, &export)
            .map(Some)
            .map_err(export_error)
    }
}

fn export_error(error: std::io::Error) -> String {
    format!("could not write the run export: {error}")
}
