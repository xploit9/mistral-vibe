//! Bound and validate the caller-owned schema and the committed model answer.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::run_export::{RunError, RunOutcome, StructuredResult};
use crate::server::{method, Client, HistoryEntry};

const MAX_SCHEMA_BYTES: u64 = 64 * 1024;
const MAX_RESPONSE_BYTES: usize = 256 * 1024;

/// Session API turn notifications may only carry status. Use committed history
/// from the current turn, rejecting earlier assistant text followed by a tool call.
pub(super) fn committed_answer(history: &Value, turn_id: Option<&str>) -> Option<String> {
    let turn_id = turn_id?;
    let entry = history.as_array()?.iter().rev().find(|entry| {
        entry["turnId"].as_str() == Some(turn_id)
            && matches!(entry["type"].as_str(), Some("message" | "effect"))
    })?;
    if entry["role"] != "assistant"
        || entry["outcome"]["type"] != "committed"
        || entry["generationStatus"] != "completed"
    {
        return None;
    }
    match HistoryEntry::from_value(entry) {
        HistoryEntry::Message(message) => Some(message.text("\n\n")),
        _ => None,
    }
}

pub(crate) fn read_output_schema(path: &Path) -> Result<Value, String> {
    let metadata = fs::metadata(path).map_err(|error| format!("read output schema: {error}"))?;
    if !metadata.is_file() {
        return Err("the output schema must be a regular file".to_owned());
    }
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(MAX_SCHEMA_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|error| format!("read output schema: {error}"))?;
    if bytes.len() as u64 > MAX_SCHEMA_BYTES {
        return Err("the output schema exceeds 64 KiB".to_owned());
    }
    serde_json::from_slice(&bytes).map_err(|_| "the output schema must be valid JSON".to_owned())
}

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Validation {
    Ready,
    Valid { value: Value },
    InvalidSchema,
    InvalidJson,
    SchemaMismatch,
}

pub(super) async fn preflight(client: &Client, schema: &Value) -> Result<(), (RunOutcome, String)> {
    match validate(client, schema, None).await {
        Ok(Validation::Ready) => Ok(()),
        Ok(Validation::InvalidSchema) => Err((
            RunOutcome::UsageError,
            "the output schema must be a valid, self-contained Draft 2020-12 schema".to_owned(),
        )),
        _ => Err((
            RunOutcome::InfrastructureFailure,
            "the app server could not preflight the output schema".to_owned(),
        )),
    }
}

pub(super) async fn validate_response(
    client: &Client,
    schema: &Value,
    answer: Option<&str>,
) -> Result<StructuredResult, (RunOutcome, RunError)> {
    let Some(answer) = answer.filter(|answer| !answer.is_empty()) else {
        return Err(invalid(
            "missing_result",
            "the turn finished without a final model answer",
        ));
    };
    if answer.len() > MAX_RESPONSE_BYTES {
        return Err(invalid(
            "result_too_large",
            "the final model answer exceeds 256 KiB",
        ));
    }
    match validate(client, schema, Some(answer)).await {
        Ok(Validation::Valid { value }) => Ok(StructuredResult { value }),
        Ok(Validation::InvalidJson) => Err(invalid(
            "invalid_json",
            "the final model answer is not valid JSON",
        )),
        Ok(Validation::SchemaMismatch) => Err(invalid(
            "schema_mismatch",
            "the final model answer fails the output schema",
        )),
        Ok(Validation::InvalidSchema) => Err(invalid(
            "schema_evaluation_failed",
            "the output schema could not evaluate the final model answer",
        )),
        _ => Err(validation_unavailable()),
    }
}

pub(super) fn validation_unavailable() -> (RunOutcome, RunError) {
    (
        RunOutcome::InfrastructureFailure,
        RunError {
            message: "the app server could not validate the final model answer".to_owned(),
            code: Some("validation_unavailable".to_owned()),
        },
    )
}

fn invalid(code: &str, message: &str) -> (RunOutcome, RunError) {
    (
        RunOutcome::InvalidResult,
        RunError {
            message: message.to_owned(),
            code: Some(code.to_owned()),
        },
    )
}

async fn validate(
    client: &Client,
    schema: &Value,
    response: Option<&str>,
) -> anyhow::Result<Validation> {
    let result = client
        .request(
            method::RUN_VALIDATE_OUTPUT,
            json!({ "outputSchema": schema, "response": response }),
        )
        .await?;
    Ok(serde_json::from_value(result)?)
}
