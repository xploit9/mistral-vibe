//! Windows VT key records reach crossterm as paste, Escape and one surrogate character.
#![cfg(windows)]

use std::fs::{File, OpenOptions};
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEvent};

use crate::common::self_exec::self_command;
use vibe_rs::platform::{configure_vt_input, restore_vt_input};
use windows_sys::Win32::System::Console::{
    FlushConsoleInputBuffer, GetConsoleMode, SetConsoleMode, WriteConsoleInputW,
    ENABLE_VIRTUAL_TERMINAL_INPUT, INPUT_RECORD, INPUT_RECORD_0, KEY_EVENT, KEY_EVENT_RECORD,
    KEY_EVENT_RECORD_0,
};
use windows_sys::Win32::System::Threading::CREATE_NEW_CONSOLE;

fn console_mode(input: &File) -> u32 {
    let mut mode = 0;
    // SAFETY: `input` is an open console handle and `mode` a valid out-parameter.
    let ok = unsafe { GetConsoleMode(input.as_raw_handle(), &mut mode) };
    assert_ne!(ok, 0, "{}", std::io::Error::last_os_error());
    mode
}

fn set_console_mode(input: &File, mode: u32) {
    // SAFETY: `input` is an open console handle and `mode` a valid input mode.
    let ok = unsafe { SetConsoleMode(input.as_raw_handle(), mode) };
    assert_ne!(ok, 0, "{}", std::io::Error::last_os_error());
}

fn vt_input(input: &File) -> bool {
    console_mode(input) & ENABLE_VIRTUAL_TERMINAL_INPUT != 0
}

fn key_record(down: bool, unit: u16) -> INPUT_RECORD {
    INPUT_RECORD {
        EventType: KEY_EVENT as u16,
        Event: INPUT_RECORD_0 {
            KeyEvent: KEY_EVENT_RECORD {
                bKeyDown: i32::from(down),
                wRepeatCount: 1,
                wVirtualKeyCode: 0,
                wVirtualScanCode: 0,
                uChar: KEY_EVENT_RECORD_0 { UnicodeChar: unit },
                dwControlKeyState: 0,
            },
        },
    }
}

fn write_units(input: &File, units: &[u16]) {
    let records: Vec<_> = units
        .iter()
        .copied()
        .map(|unit| key_record(true, unit))
        .collect();
    let mut written = 0;
    // SAFETY: `input` is an open console handle and `records` is a live array.
    let ok = unsafe {
        WriteConsoleInputW(
            input.as_raw_handle(),
            records.as_ptr(),
            records.len() as u32,
            &mut written,
        )
    };
    assert_ne!(ok, 0, "{}", std::io::Error::last_os_error());
    assert_eq!(written, records.len() as u32);
}

fn write_ascii(input: &File, bytes: &[u8]) {
    let units: Vec<_> = bytes.iter().map(|&byte| u16::from(byte)).collect();
    write_units(input, &units);
}

#[test]
fn vt_records_keep_paste_escape_and_surrogate_keys() {
    let output = self_command(&test_name!("helper_vt_records_in_new_console"))
        .creation_flags(CREATE_NEW_CONSOLE)
        .env("ORCA_TERMINAL_HANDLE", "test")
        .output()
        .expect("run helper in its own console");
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
#[ignore]
fn helper_vt_records_in_new_console() {
    let input = OpenOptions::new()
        .read(true)
        .write(true)
        .open("CONIN$")
        .expect("open console input");
    let original = console_mode(&input) & !ENABLE_VIRTUAL_TERMINAL_INPUT;
    set_console_mode(&input, original);
    crossterm::terminal::enable_raw_mode().expect("enable raw mode");
    set_console_mode(
        &input,
        console_mode(&input) & !ENABLE_VIRTUAL_TERMINAL_INPUT,
    );

    let changed = configure_vt_input();
    assert!(changed);
    assert!(vt_input(&input));

    // SAFETY: `input` is an open console handle.
    let flushed = unsafe { FlushConsoleInputBuffer(input.as_raw_handle()) };
    assert_ne!(flushed, 0, "{}", std::io::Error::last_os_error());

    write_ascii(&input, b"\x1b[200~ab\x1b[201~");
    assert_eq!(
        event::read().expect("read paste"),
        Event::Paste("ab".into())
    );

    write_units(&input, &[u16::from(b'\x1b')]);
    assert!(!event::poll(Duration::from_millis(1)).unwrap());
    write_ascii(&input, b"[200~ab\x1b[201~");
    assert_eq!(
        event::read().expect("read split paste"),
        Event::Paste("ab".into())
    );

    write_units(&input, &[u16::from(b'\x1b')]);
    assert!(matches!(
        event::read().expect("read escape"),
        Event::Key(KeyEvent {
            code: KeyCode::Esc,
            ..
        })
    ));

    let mut records = vec![key_record(false, u16::from(b'x')), key_record(true, 0xD83D)];
    records.push(key_record(true, 0xDE00));
    let mut written = 0;
    // SAFETY: `input` is an open console handle and `records` is a live array.
    let ok = unsafe {
        WriteConsoleInputW(
            input.as_raw_handle(),
            records.as_ptr(),
            records.len() as u32,
            &mut written,
        )
    };
    assert_ne!(ok, 0, "{}", std::io::Error::last_os_error());
    assert_eq!(written, records.len() as u32);
    assert!(matches!(
        event::read().expect("read surrogate"),
        Event::Key(KeyEvent {
            code: KeyCode::Char('\u{1F600}'),
            ..
        })
    ));

    restore_vt_input(changed);
    assert!(!vt_input(&input));
    crossterm::terminal::disable_raw_mode().expect("disable raw mode");
}
