//! The launch file beside the executable: what a wrapper launcher would set.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::Deserialize;

static APP_SERVER_ENV: OnceLock<Vec<(String, String)>> = OnceLock::new();

/// `<exe>.launch.json`: `env` replaces this process's variables (an empty value
/// removes one); `app_server_env` reaches the app-server child only.
#[derive(Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LaunchFile {
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub app_server_env: BTreeMap<String, String>,
}

pub fn parse_launch_file(text: &str) -> serde_json::Result<LaunchFile> {
    serde_json::from_str(text)
}

/// Apply the running executable's launch file, if it has one. Call first in
/// `main`, before any thread or child starts.
pub fn apply_launch_file() -> Result<(), String> {
    let Ok(exe) = std::env::current_exe() else {
        return Ok(());
    };
    let path = exe.with_extension("launch.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    let file = parse_launch_file(&text).map_err(|error| format!("{}: {error}", path.display()))?;
    for (key, value) in &file.env {
        if value.is_empty() {
            std::env::remove_var(key);
        } else {
            std::env::set_var(key, value);
        }
    }
    let _ = APP_SERVER_ENV.set(file.app_server_env.into_iter().collect());
    Ok(())
}

/// Variables the launch file gives the app-server child only.
pub fn app_server_env() -> &'static [(String, String)] {
    APP_SERVER_ENV.get().map_or(&[], Vec::as_slice)
}
