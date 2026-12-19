//! Apply advisor selections through the app server's config writer.

use std::sync::Arc;

use serde_json::Value;

use crate::app::App;
use crate::commands::submission::new_message_id;
use crate::config_write::{self, Scope};
use crate::server::{Client, RuntimeSnapshot};
use crate::transcript::local;

use super::{open_mode, Event, Mode, OFF_LABEL};

/// Resolve a direct argument against the same catalogue the picker offers.
pub fn advisor_alias<'a>(app: &App, input: &'a str) -> Option<&'a str> {
    if input.eq_ignore_ascii_case("off") {
        return Some("");
    }
    app.model_picker
        .models
        .iter()
        .any(|model| model.alias == input)
        .then_some(input)
}

pub fn command(app: &mut App, client: &Arc<Client>, input: &str) {
    if app.model_picker.advisor_model.is_none() {
        local::add_command_error(
            &mut app.view.transcript,
            &new_message_id(),
            "Advisor selection is unavailable on this app server.",
        );
        return;
    }
    if input.is_empty() {
        return open_mode(app, client, Mode::Advisor);
    }
    let Some(alias) = advisor_alias(app, input) else {
        return local::add_command_error(
            &mut app.view.transcript,
            &new_message_id(),
            &format!("Unknown advisor model {input}. Use /advisor to see available models."),
        );
    };
    commit(app, client, alias, Scope::Saved);
}

pub(super) fn commit(app: &App, client: &Arc<Client>, alias: &str, scope: Scope) {
    let Some(session_id) = app.session.session_id.clone() else {
        return;
    };
    let ops = config_write::pick_ops("/advisor_model", alias, scope);
    let requested = alias.to_owned();
    let client = client.clone();
    crate::ui_event::spawn(app, async move {
        match config_write::write(&client, &session_id, ops, "app-server advisor update").await {
            Ok(response) => Event::AdvisorWritten {
                response,
                requested,
                scope,
            },
            Err(error) => Event::Failed(format!("Failed to apply advisor selection. {error}")),
        }
    });
}

pub(super) fn written(app: &mut App, response: &Value, requested: &str, scope: Scope) {
    let parked = config_write::is_parked(response);
    if !parked {
        crate::event_handler::apply_response_runtime(app, response);
    }
    let effective = RuntimeSnapshot::config(response).and_then(|config| config.advisor_model);
    let id = new_message_id();
    let transcript = &mut app.view.transcript;
    match effective.as_deref() {
        Some(alias) if alias != requested => local::add_command_warning(
            transcript,
            &id,
            &format!(
                "Requested advisor {}. Current advisor is {}.",
                label(requested),
                label(alias)
            ),
        ),
        Some(_) if parked => {
            local::add_status(transcript, &id, crate::thinking_picker::PARKED_MESSAGE)
        }
        Some(alias) => {
            let suffix = match scope {
                Scope::Saved => "",
                Scope::Session => " for this session",
            };
            local::add_status(
                transcript,
                &id,
                &format!("Advisor set to {}{suffix}.", label(alias)),
            );
        }
        None => local::add_command_warning(
            transcript,
            &id,
            "The app server did not confirm the advisor setting.",
        ),
    }
}

fn label(alias: &str) -> &str {
    match alias {
        "" => OFF_LABEL,
        alias => alias,
    }
}
