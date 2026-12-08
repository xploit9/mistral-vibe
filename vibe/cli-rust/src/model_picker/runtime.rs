//! The model picker's catalogue and current choices from the app-server runtime.

use serde_json::Value;

use crate::app::{App, ModelOption};
use crate::server::{ModelView, RuntimeSnapshot};
use crate::thinking_picker::THINKING_LEVELS;

use super::{rows, selected_alias, Row, UNPINNED_ACTIVE_MODEL};

/// Refresh the model snapshot from a `runtime/read` or `runtime/updated` value.
pub fn apply_runtime(app: &mut App, response: &Value) {
    let Some(config) = RuntimeSnapshot::config(response) else {
        return;
    };
    let highlighted = app.model_picker.open.then(|| selected_alias(app)).flatten();
    app.model_picker.has_locked_models = config.models.iter().any(|m| m.requires.is_some());
    let mut models: Vec<ModelOption> = config.models.into_iter().filter_map(model_option).collect();
    // Two catalogue entries can share a display name; their aliases tell the rows apart.
    let names: Vec<String> = models
        .iter()
        .map(|model| model.display_name.clone())
        .collect();
    for model in &mut models {
        if names
            .iter()
            .filter(|name| **name == model.display_name)
            .count()
            > 1
        {
            model.display_name = format!("{} ({})", model.display_name, model.alias);
        }
    }
    let alias = config.default_model_alias;
    app.model_picker.default_display_name = models
        .iter()
        .find(|model| model.alias == alias)
        .map_or_else(|| alias.clone(), |model| model.display_name.clone());
    app.model_picker.models = models;
    app.model_picker.current_model = config.active_model.map(|m| m.alias).unwrap_or_default();
    app.model_picker.advisor_model = config.advisor_model;
    app.model_picker.is_pinned = config.active_model_pinned;
    app.model_picker.default_alias = alias;
    if app.model_picker.open {
        keep_highlight(app, highlighted.as_deref());
    }
}

/// After a runtime update, keep the highlight on the same row or the nearest one.
fn keep_highlight(app: &mut App, alias: Option<&str>) {
    let rows = rows(app);
    let index = rows.iter().position(|row| match row {
        Row::Default => alias == Some(UNPINNED_ACTIVE_MODEL),
        Row::Model(i) => alias == Some(app.model_picker.models[*i].alias.as_str()),
        Row::Note => false,
    });
    let selected = app.model_picker.list.selected();
    match index {
        Some(index) => app.model_picker.list.highlight(index),
        None if selected >= rows.len() => {
            app.model_picker.list.select(rows.len().saturating_sub(1))
        }
        None => {}
    }
}

fn model_option(model: ModelView) -> Option<ModelOption> {
    if model.alias.is_empty() || model.requires.is_some() {
        return None;
    }
    // Older servers omit the per-model set; fall back to the canonical five (ADR 0014).
    let thinking_levels = match model.thinking_levels.is_empty() {
        true => THINKING_LEVELS.iter().map(|it| it.to_string()).collect(),
        false => model.thinking_levels,
    };
    Some(ModelOption {
        display_name: model.display_name.unwrap_or_else(|| model.alias.clone()),
        alias: model.alias,
        thinking: model.thinking.unwrap_or_default(),
        thinking_levels,
    })
}
