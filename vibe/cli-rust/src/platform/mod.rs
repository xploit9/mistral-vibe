//! OS-specific queries, one implementation per platform.

mod process;

pub use process::{current_process_start_time, process_start_time};

#[cfg(windows)]
mod windows;

#[cfg(windows)]
pub use windows::{
    configure_vt_input, disable_window_input, enable_window_input, in_orca_terminal,
    keep_input_mode, on_altgr_layer, restore_vt_input,
};

#[cfg(windows)]
use windows::vt_output;

/// Only the Windows console needs resize events requested; elsewhere nothing is added.
#[cfg(not(windows))]
pub fn enable_window_input() -> bool {
    false
}

#[cfg(not(windows))]
pub fn disable_window_input() {}

/// Only the Windows console has a VT input mode to set.
#[cfg(not(windows))]
pub fn configure_vt_input() -> bool {
    false
}

#[cfg(not(windows))]
pub fn restore_vt_input(_: bool) {}

/// Only Orca's Windows terminal has VT input framing to preserve.
#[cfg(not(windows))]
pub fn in_orca_terminal() -> bool {
    false
}

#[cfg(not(windows))]
pub fn keep_input_mode() {}

/// Whether the active keyboard layout types `c` with AltGr; only Windows reports AltGr as Ctrl+Alt.
#[cfg(not(windows))]
pub fn on_altgr_layer(_: char) -> bool {
    false
}

/// Whether stdout is a terminal that processes VT sequences instead of printing them as text.
pub fn vt_terminal() -> bool {
    use std::io::IsTerminal;
    std::io::stdout().is_terminal() && vt_output()
}

/// Only a legacy Windows console prints VT sequences as text.
#[cfg(not(windows))]
fn vt_output() -> bool {
    true
}
