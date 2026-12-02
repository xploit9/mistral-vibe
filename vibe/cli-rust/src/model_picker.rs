//! Searchable `/model` and `/advisor` picker with a leading Default or Off row.

use std::cmp::Reverse;
use std::sync::Arc;

use crossterm::event::{KeyEvent, MouseEvent};
use serde_json::Value;

use crate::app::{App, ModelOption, Severity};
use crate::config_write::Scope;
use crate::event_handler;
use crate::option_list::Click;
use crate::search_field::{self, Press};
use crate::selection::RegionId;
use crate::server::Client;
use crate::thinking_picker::{self, ModelPick};
use crate::utils::fuzzy;

mod advisor;
mod catalog_check;
mod runtime;
pub use advisor::{advisor_alias, command as advisor_command};
pub use catalog_check::CHECKING_LABEL;
pub use runtime::apply_runtime;

/// Alias persisted for the Default (unpinned) row.
pub const UNPINNED_ACTIVE_MODEL: &str = "";

/// Label of the Default row, and its search text.
pub const DEFAULT_LABEL: &str = "Default";
/// Label of the advisor's disabled row, and its search text.
pub const OFF_LABEL: &str = "Off";
/// Row shown when the filter matches nothing.
pub const NO_MATCHES_LABEL: &str = "No matching models";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Model,
    Advisor,
}

impl Mode {
    pub fn default_label(self) -> &'static str {
        match self {
            Self::Model => DEFAULT_LABEL,
            Self::Advisor => OFF_LABEL,
        }
    }
}

/// One visible row of the picker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    /// The unpinned Default entry or the advisor's Off entry.
    Default,
    /// A model of `ModelPicker::models`.
    Model(usize),
    /// The filter matched nothing; cannot take the highlight.
    Note,
}

impl Row {
    pub fn selectable(&self) -> bool {
        !matches!(self, Self::Note)
    }
}

/// A `/config` field write's server answer, applied on the main thread.
pub enum Event {
    /// Runtime returned by `config/write`.
    Written(Value),
    /// Answer to an advisor write, with the requested alias and scope.
    AdvisorWritten {
        response: Value,
        requested: String,
        scope: Scope,
    },
    /// The write failed; the message names the field and the server's reason.
    Failed(String),
    /// The catalog check opening the picker answered, whatever its outcome.
    Checked,
}

/// Apply the server's answer.
pub fn apply_event(app: &mut App, event: Event) {
    match event {
        Event::Written(runtime) => event_handler::apply_runtime_value(app, &runtime),
        Event::AdvisorWritten {
            response,
            requested,
            scope,
        } => advisor::written(app, &response, &requested, scope),
        Event::Failed(message) => crate::notices::inline(app, Severity::Error, &message),
        Event::Checked => {
            app.model_picker.checks_in_flight = app.model_picker.checks_in_flight.saturating_sub(1);
        }
    }
}

/// Apply an advisor pick immediately, or hand a model pick to the thinking picker.
pub fn select(app: &mut App, client: &Arc<Client>, scope: Scope) {
    let Some(alias) = selected_alias(app) else {
        return;
    };
    let searched = !app.model_picker.search.query.trim().is_empty();
    cancel(app);
    if app.model_picker.mode == Mode::Advisor {
        return advisor::commit(app, client, &alias, scope);
    }
    let target = match alias.as_str() {
        UNPINNED_ACTIVE_MODEL => app.model_picker.default_alias.clone(),
        _ => alias.clone(),
    };
    let option = app.model_picker.models.iter().find(|m| m.alias == target);
    let Some((thinking, levels)) = option.map(|m| (m.thinking.clone(), m.thinking_levels.clone()))
    else {
        let pick = ModelPick {
            alias,
            target: String::new(),
            scope,
            searched,
        };
        thinking_picker::commit_model(app, client, &pick);
        return;
    };
    let pick = ModelPick {
        alias,
        target,
        scope,
        searched,
    };
    thinking_picker::open_for_model(app, pick, thinking, levels);
}

/// Open the picker highlighted on the current choice, and check the catalog
/// for models a plan upgrade unlocked.
pub fn open(app: &mut App, client: &Arc<Client>) {
    open_mode(app, client, Mode::Model);
}

fn open_mode(app: &mut App, client: &Arc<Client>, mode: Mode) {
    app.model_picker.mode = mode;
    app.model_picker.search = search_field::Search::default();
    app.model_picker.list = crate::option_list::OptionList::new(current_index(app));
    app.model_picker.open = true;
    if mode == Mode::Model {
        crate::model_selection::opened(app, crate::model_selection::Picker::Model);
    }
    catalog_check::start(app, client);
}

/// Pre-selected row: the current choice's row, else the leading row.
fn current_index(app: &App) -> usize {
    let current = current_row(app);
    rows(app)
        .iter()
        .position(|row| Some(*row) == current)
        .unwrap_or(0)
}

/// The current choice's row in the open mode, if available in the catalogue.
pub fn current_row(app: &App) -> Option<Row> {
    let picker = &app.model_picker;
    let alias = match picker.mode {
        Mode::Model if !picker.is_pinned => return Some(Row::Default),
        Mode::Model => picker.current_model.as_str(),
        Mode::Advisor => match picker.advisor_model.as_deref()? {
            "" => return Some(Row::Default),
            alias => alias,
        },
    };
    picker
        .models
        .iter()
        .position(|m| m.alias == alias)
        .map(Row::Model)
}

/// The visible rows: with an empty query the leading row then every model in
/// config order; with a query the matches, best fuzzy score first, or a single
/// note row when nothing matches.
pub fn rows(app: &App) -> Vec<Row> {
    let query = app.model_picker.search.query.trim();
    if query.is_empty() {
        let mut rows = vec![Row::Default];
        rows.extend((0..app.model_picker.models.len()).map(Row::Model));
        return rows;
    }
    let mut scored: Vec<(i64, Row)> = Vec::new();
    if let Some(score) = fuzzy::score(query, app.model_picker.mode.default_label()) {
        scored.push((score, Row::Default));
    }
    scored.extend(
        app.model_picker
            .models
            .iter()
            .enumerate()
            .filter_map(|(index, model)| {
                model_score(query, model).map(|score| (score, Row::Model(index)))
            }),
    );
    if scored.is_empty() {
        return vec![Row::Note];
    }
    scored.sort_by_key(|(score, _)| Reverse(*score));
    scored.into_iter().map(|(_, row)| row).collect()
}

/// Best fuzzy score of a model's display name and alias.
fn model_score(query: &str, model: &ModelOption) -> Option<i64> {
    [
        fuzzy::score(query, &model.display_name),
        fuzzy::score(query, &model.alias),
    ]
    .into_iter()
    .flatten()
    .max()
}

/// Move the highlight up/down by one over the visible rows, wrapping at the ends.
pub fn navigate(app: &mut App, down: bool) {
    let rows = rows(app);
    app.model_picker.list.step(down, rows.len(), true, |index| {
        rows.get(index).is_some_and(Row::selectable)
    });
}

/// Alias for the highlighted row (`""` for Default or Off); none on the no-match note.
pub fn selected_alias(app: &App) -> Option<String> {
    match rows(app).get(app.model_picker.list.selected())? {
        Row::Model(i) => Some(app.model_picker.models[*i].alias.clone()),
        Row::Default => Some(UNPINNED_ACTIVE_MODEL.to_owned()),
        Row::Note => None,
    }
}

/// Close the picker without persisting (Esc / cancel).
pub fn cancel(app: &mut App) {
    app.model_picker.open = false;
    app.model_picker.search = search_field::Search::default();
}

/// Route a key through the search field; false when the list handles it.
pub fn handle_search_key(app: &mut App, key: &KeyEvent) -> bool {
    search_field::handle_key(&mut app.model_picker.search, key)
        .handled(|| app.model_picker.list.reset())
}

/// Paste into the search field; ignored when it is not focused.
pub fn paste_search(app: &mut App, text: &str) {
    if !search_field::paste(&mut app.model_picker.search, text) {
        return;
    }
    app.model_picker.list.reset();
}

/// A click on the search row focuses the field.
pub fn focus_search(app: &mut App) {
    app.model_picker.search.focused = true;
    app.model_picker.list.reset_viewport();
}

/// A press on the search field focuses it; a press on a row leaves the field;
/// a click on the highlighted row confirms, like Enter.
pub fn mouse(app: &mut App, event: MouseEvent, client: &Arc<Client>) {
    let at = (event.column, event.row);
    let click = crate::mouse::option_gesture(app, event, RegionId::BottomApp, |app| {
        &mut app.model_picker.list
    });
    let on_option = app.model_picker.list.index_at(at).is_some();
    if search_field::press(&mut app.model_picker.search, &event, true, on_option) == Press::Field {
        focus_search(app);
        return;
    }
    if matches!(click, Some(Click::Confirm(_))) {
        select(app, client, Scope::Saved);
    }
}
