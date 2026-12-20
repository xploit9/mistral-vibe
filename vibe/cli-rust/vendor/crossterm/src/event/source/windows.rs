use std::time::{Duration, Instant};

use crossterm_winapi::{Console, ConsoleMode, Handle, InputRecord, KeyEventRecord};
use winapi::um::wincon::ENABLE_VIRTUAL_TERMINAL_INPUT;

#[path = "../sys/unix/parse.rs"]
mod parse_vt;

const ESCAPE_WAIT: Duration = Duration::from_millis(25);

use crate::event::{
    sys::windows::{parse::MouseButtonsPressed, poll::WinApiPoll},
    Event,
};

#[cfg(feature = "event-stream")]
use crate::event::sys::Waker;
use crate::event::{
    source::EventSource,
    sys::windows::parse::{handle_key_event, handle_mouse_event},
    timeout::PollTimeout,
    InternalEvent,
};

pub(crate) struct WindowsEventSource {
    console: Console,
    console_mode: ConsoleMode,
    poll: WinApiPoll,
    surrogate_buffer: Option<u16>,
    vt_surrogate: Option<u16>,
    vt_bytes: Vec<u8>,
    escape_deadline: Option<Instant>,
    mouse_buttons_pressed: MouseButtonsPressed,
}

impl WindowsEventSource {
    pub(crate) fn new() -> std::io::Result<WindowsEventSource> {
        let input = Handle::current_in_handle()?;
        let console = Console::from(input.clone());
        let console_mode = ConsoleMode::from(input);
        Ok(WindowsEventSource {
            console,
            console_mode,

            #[cfg(not(feature = "event-stream"))]
            poll: WinApiPoll::new(),
            #[cfg(feature = "event-stream")]
            poll: WinApiPoll::new()?,

            surrogate_buffer: None,
            vt_surrogate: None,
            vt_bytes: Vec::new(),
            escape_deadline: None,
            mouse_buttons_pressed: MouseButtonsPressed::default(),
        })
    }

    fn read_vt_key(&mut self, record: KeyEventRecord) -> Option<InternalEvent> {
        if !record.key_down {
            return None;
        }
        let unit = record.u_char;
        if (0xD800..=0xDBFF).contains(&unit) {
            self.vt_surrogate = Some(unit);
            return None;
        }
        let character = match self.vt_surrogate.take() {
            Some(high) if (0xDC00..=0xDFFF).contains(&unit) => {
                char::decode_utf16([high, unit]).next()?.ok()?
            }
            _ => char::from_u32(u32::from(unit)).unwrap_or(char::REPLACEMENT_CHARACTER),
        };
        let mut encoded = [0; 4];
        self.vt_bytes
            .extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
        self.escape_deadline = (self.vt_bytes == b"\x1b").then(|| Instant::now() + ESCAPE_WAIT);
        self.parse_vt(true)
    }

    fn parse_vt(&mut self, more: bool) -> Option<InternalEvent> {
        let parsed = parse_vt::parse_event(&self.vt_bytes, more);
        if !matches!(parsed, Ok(None)) {
            self.vt_bytes.clear();
            self.escape_deadline = None;
        }
        parsed.ok().flatten()
    }
}

fn vt_input_enabled(console_mode: &ConsoleMode) -> bool {
    console_mode
        .mode()
        .is_ok_and(|mode| mode & ENABLE_VIRTUAL_TERMINAL_INPUT != 0)
}

impl EventSource for WindowsEventSource {
    fn try_read(&mut self, timeout: Option<Duration>) -> std::io::Result<Option<InternalEvent>> {
        let poll_timeout = PollTimeout::new(timeout);

        loop {
            let mut wait = poll_timeout.leftover();
            if let Some(deadline) = self.escape_deadline {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() && self.console.number_of_console_input_events()? == 0 {
                    return Ok(self.parse_vt(false));
                }
                wait = Some(wait.map_or(remaining, |limit| limit.min(remaining)));
            }
            if let Some(event_ready) = self.poll.poll(wait)? {
                let number = self.console.number_of_console_input_events()?;
                if event_ready && number != 0 {
                    let event = match self.console.read_single_input_event()? {
                        // VT input preserves bracketed-paste framing in raw key records.
                        InputRecord::KeyEvent(record)
                            if record.virtual_key_code == 0
                                && record.virtual_scan_code == 0
                                && vt_input_enabled(&self.console_mode) =>
                        {
                            if let Some(event) = self.read_vt_key(record) {
                                return Ok(Some(event));
                            }
                            None
                        }
                        InputRecord::KeyEvent(record) => {
                            handle_key_event(record, &mut self.surrogate_buffer)
                        }
                        InputRecord::MouseEvent(record) => {
                            let mouse_event =
                                handle_mouse_event(record, &self.mouse_buttons_pressed);
                            self.mouse_buttons_pressed = MouseButtonsPressed {
                                left: record.button_state.left_button(),
                                right: record.button_state.right_button(),
                                middle: record.button_state.middle_button(),
                            };

                            mouse_event
                        }
                        InputRecord::WindowBufferSizeEvent(record) => {
                            // windows starts counting at 0, unix at 1, add one to replicate unix behaviour.
                            Some(Event::Resize(
                                (record.size.x as i32 + 1) as u16,
                                (record.size.y as i32 + 1) as u16,
                            ))
                        }
                        InputRecord::FocusEvent(record) => {
                            let event = if record.set_focus {
                                Event::FocusGained
                            } else {
                                Event::FocusLost
                            };
                            Some(event)
                        }
                        _ => None,
                    };

                    if let Some(event) = event {
                        return Ok(Some(InternalEvent::Event(event)));
                    }
                }
            }

            if poll_timeout.elapsed() {
                return Ok(None);
            }
        }
    }

    #[cfg(feature = "event-stream")]
    fn waker(&self) -> Waker {
        self.poll.waker()
    }
}
