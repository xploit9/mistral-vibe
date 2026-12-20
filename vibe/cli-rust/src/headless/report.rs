//! Assembling the run's report for the export: runtime stats, cost, and the
//! session's stop.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use tokio::time::Instant;

use super::drive::RunState;
use super::structured;
use super::subagents::read_subagents;
use crate::headless_history::read_history;
use crate::headless_run::StopRequests;
use crate::run_export::{
    ApprovalPolicy, ApprovalProvenance, ApprovalSource, RunError, RunOutcome, RunReport, RunResult,
    RunUsage, RunWarning, TurnStop,
};
use crate::server::{method, ConfigIssue, RuntimeReadParams, RuntimeSnapshot};

/// Build the final report, within the one grace period: read runtime stats,
/// then stop the session — session/stop closes the session server-side,
/// which would make runtime/read fail, so the order matters. A session that
/// was created is stopped on every path, so a failure during startup leaves
/// none behind.
#[allow(clippy::too_many_arguments)]
pub(super) async fn build_report(
    state: &Arc<Mutex<RunState>>,
    stop: &Arc<StopRequests>,
    outcome: RunOutcome,
    stop_reason: Option<TurnStop>,
    error: Option<RunError>,
    final_response: Option<String>,
    output_schema: Option<&Value>,
    grace_ends: Instant,
) -> RunReport {
    let (
        client,
        session_id,
        config,
        usage_baseline,
        run_warnings,
        workspace_dir,
        turn_id,
        collect_approval,
    ) = {
        let state = state.lock().unwrap();
        (
            state.client.clone(),
            state.session_id.clone(),
            state.config.clone(),
            state.usage_baseline.clone(),
            state.warnings.clone(),
            state.workspace_dir.clone(),
            state.turn_id.clone(),
            state.collect_approval_provenance,
        )
    };

    let mut usage = None;
    let mut cost_usd = None;
    let mut session_dir = None;
    let mut steps = None;
    let mut warnings = None;
    let mut rt_config = None;
    let mut subagents = Vec::new();
    let mut approval_provenance = None;
    let mut validation = None;
    if let (Some(client), Some(session_id)) = (client, session_id.clone()) {
        // Read runtime for final stats and session log path.
        let runtime_params = RuntimeReadParams {
            session_id: session_id.clone(),
        };
        let runtime_value = serde_json::to_value(&runtime_params).unwrap_or_default();
        let runtime = tokio::time::timeout_at(
            grace_ends,
            client.request(method::RUNTIME_READ, runtime_value),
        )
        .await
        .ok()
        .and_then(|r| r.ok());

        if let Some(rt) = runtime {
            let snapshot = RuntimeSnapshot::read(&rt).unwrap_or_default();
            let stats = usage_baseline.run_stats(&snapshot.stats);
            let run_usage = RunUsage {
                input_tokens: stats.session_prompt_tokens,
                output_tokens: stats.session_completion_tokens,
                cached_input_tokens: stats.session_cached_tokens,
                total_tokens: stats.total_tokens(),
            };
            let cost = stats.cost();
            session_dir = rt
                .pointer("/sessionLog/path")
                .and_then(Value::as_str)
                .map(PathBuf::from);
            steps = stats.model_calls;
            warnings = runtime_warnings(snapshot.issues);
            rt_config = rt.get("config").cloned();
            approval_provenance = rt
                .get("approvalProvenance")
                .cloned()
                .and_then(|provenance| serde_json::from_value(provenance).ok());
            if collect_approval && approval_provenance.is_none() {
                let bypass_tool_permissions = rt
                    .pointer("/runtime/bypassToolPermissions")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let policy = rt
                    .pointer("/runtime/activeApprovalPolicy/name")
                    .and_then(Value::as_str);
                if bypass_tool_permissions || policy.is_some() {
                    if let Some(turn_id) = turn_id.as_deref() {
                        if let Ok(Ok(history)) =
                            tokio::time::timeout_at(grace_ends, read_history(&client, &session_id))
                                .await
                        {
                            approval_provenance = journal_approvals(
                                &history,
                                turn_id,
                                policy,
                                bypass_tool_permissions,
                            );
                            if rt["sandboxed"].as_bool() == Some(false) {
                                if let Some(snapshot) = &mut approval_provenance {
                                    snapshot.filesystem_enforcement = Some(false);
                                    snapshot.network_enforcement = Some(false);
                                }
                            }
                        }
                    }
                }
            }
            usage = Some(run_usage.clone());
            cost_usd = Some(cost);
        }

        // Read while the session is live: stopping it closes its subagents.
        subagents = read_subagents(&client, &session_id, grace_ends).await;

        if outcome == RunOutcome::Finished {
            if let Some(schema) = output_schema {
                validation = Some(
                    tokio::time::timeout_at(
                        grace_ends,
                        structured::validate_response(&client, schema, final_response.as_deref()),
                    )
                    .await
                    .unwrap_or_else(|_| Err(structured::validation_unavailable())),
                );
            }
        }

        // Stop the session (persistence boundary), within the grace.
        let _ = tokio::time::timeout_at(
            grace_ends,
            client.request(method::SESSION_STOP, json!({ "sessionId": session_id })),
        )
        .await;
    }

    // The run's own warnings come after the runtime's.
    let warnings = match (warnings, run_warnings) {
        (warnings, run) if run.is_empty() => warnings,
        (warnings, run) => Some(warnings.into_iter().flatten().chain(run).collect()),
    };

    // The runtime snapshot holds the same config view as config/effective/read.
    let config = config.or(rt_config);

    // However the run then ended, the server's abort is why.
    let (outcome, error) = match stop.abort_error() {
        Some(abort) => (RunOutcome::Aborted, Some(abort)),
        None => (outcome, error),
    };
    let outcome = final_outcome(outcome, &error, stop);
    let (outcome, error, structured_result) = match (outcome, output_schema, validation) {
        (RunOutcome::Finished, Some(_), Some(Ok(result))) => (outcome, error, Some(result)),
        (RunOutcome::Finished, Some(_), validation) => {
            let (outcome, error) = match validation {
                Some(Err(failure)) => failure,
                _ => structured::validation_unavailable(),
            };
            (outcome, Some(error), None)
        }
        _ => (outcome, error, None),
    };

    RunReport {
        result: RunResult {
            outcome,
            stop_reason,
            error,
            session_id,
            usage,
            cost_usd,
            steps,
            config,
            warnings,
        },
        final_response,
        session_dir,
        subagents,
        approval_provenance,
        workspace_dir,
        structured_result,
    }
}

fn journal_approvals(
    history: &Value,
    turn_id: &str,
    policy: Option<&str>,
    bypass_tool_permissions: bool,
) -> Option<ApprovalProvenance> {
    let policy_at_snapshot = if bypass_tool_permissions {
        ApprovalPolicy::Bypass
    } else {
        match policy {
            Some("ask") => ApprovalPolicy::Ask,
            Some("accept-edits") => ApprovalPolicy::AcceptEdits,
            Some("smart-approve") => ApprovalPolicy::Smart,
            Some("auto-approve") => ApprovalPolicy::Bypass,
            _ => return None,
        }
    };
    let mut result = ApprovalProvenance {
        policy_at_snapshot,
        execute: Default::default(),
        skip: Default::default(),
        filesystem_enforcement: None,
        network_enforcement: None,
    };
    for entry in history
        .as_array()?
        .iter()
        .filter(|entry| entry["type"] == "effect" && entry["turnId"] == turn_id)
    {
        let state = &entry["state"];
        let Ok(source) = serde_json::from_value::<ApprovalSource>(state["approvalSource"].clone())
        else {
            continue;
        };
        let counts = match state["decision"].as_str() {
            Some("execute") => &mut result.execute,
            Some("skip") => &mut result.skip,
            _ => continue,
        };
        *counts.entry(source).or_default() += 1;
    }
    Some(result)
}

/// The report's outcome: the client-owned turn limit wins over a turn that
/// ended on its own. Runtime-owned budget outcomes already arrived with the
/// completed turn. External stops lose to a finished turn, and errors still win.
pub fn final_outcome(
    outcome: RunOutcome,
    error: &Option<RunError>,
    stop: &StopRequests,
) -> RunOutcome {
    if error.is_some() {
        return outcome;
    }
    match stop.requested_outcome() {
        Some(RunOutcome::TurnLimit) => RunOutcome::TurnLimit,
        _ => outcome,
    }
}

/// Map the runtime snapshot's config issues to export warnings. Empty issues
/// mean no warnings, so the field is left out of the export.
fn runtime_warnings(issues: Vec<ConfigIssue>) -> Option<Vec<RunWarning>> {
    let warnings: Vec<RunWarning> = issues
        .into_iter()
        .map(|issue| RunWarning {
            message: issue.message,
            // A process-wide issue, such as a run-server log level, names no file.
            source: (!issue.file.is_empty()).then_some(issue.file),
        })
        .collect();
    (!warnings.is_empty()).then_some(warnings)
}

#[cfg(test)]
mod tests;
