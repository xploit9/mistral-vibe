//! Process identity for persisted headless-run claims.

#[cfg(windows)]
mod imp {
    use std::io;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

    use windows_sys::Win32::Foundation::{
        ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER, FILETIME, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessTimes, OpenProcess, WaitForSingleObject,
        PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
    };

    fn creation_time(handle: HANDLE) -> io::Result<u64> {
        let mut times = [FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        }; 4];
        let [created, exited, kernel, user] = &mut times;
        // SAFETY: the four FILETIMEs outlive the call, which writes each once.
        if unsafe { GetProcessTimes(handle, created, exited, kernel, user) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
    }

    pub fn process_start_time(pid: u32) -> io::Result<Option<u64>> {
        // SAFETY: plain call; a non-null handle is owned below.
        let handle = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                0,
                pid,
            )
        };
        if handle.is_null() {
            let error = io::Error::last_os_error();
            // The run was started by this user, so a process this user cannot open is not that run.
            return if matches!(
                error.raw_os_error(),
                Some(code)
                    if code == ERROR_INVALID_PARAMETER as i32
                        || code == ERROR_ACCESS_DENIED as i32
            ) {
                Ok(None)
            } else {
                Err(error)
            };
        }
        // SAFETY: OpenProcess returned a fresh owned handle.
        let handle = unsafe { OwnedHandle::from_raw_handle(handle) };
        // SAFETY: the process handle is open and the zero timeout only checks liveness.
        match unsafe { WaitForSingleObject(handle.as_raw_handle(), 0) } {
            WAIT_OBJECT_0 => Ok(None),
            WAIT_TIMEOUT => creation_time(handle.as_raw_handle()).map(Some),
            _ => Err(io::Error::last_os_error()),
        }
    }

    pub fn current_process_start_time() -> io::Result<u64> {
        // SAFETY: the pseudo-handle of this process needs no closing.
        creation_time(unsafe { GetCurrentProcess() })
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::fs;
    use std::io;

    fn parse_start_time(stat: &str) -> io::Result<Option<u64>> {
        let (_, after_comm) = stat
            .rsplit_once(')')
            .ok_or_else(|| invalid("malformed process stat"))?;
        let mut fields = after_comm.split_whitespace();
        let state = fields
            .next()
            .ok_or_else(|| invalid("malformed process stat"))?;
        if matches!(state, "Z" | "X" | "x") {
            return Ok(None);
        }
        let start = fields
            .nth(18)
            .ok_or_else(|| invalid("malformed process stat"))?;
        start
            .parse()
            .map(Some)
            .map_err(|_| invalid("malformed process start time"))
    }

    pub fn process_start_time(pid: u32) -> io::Result<Option<u64>> {
        let path = format!("/proc/{pid}/stat");
        let stat = match fs::read_to_string(path) {
            Ok(stat) => stat,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        parse_start_time(&stat)
    }

    pub fn current_process_start_time() -> io::Result<u64> {
        process_start_time(std::process::id())?
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "current process is missing"))
    }

    fn invalid(message: &'static str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, message)
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::c_void;
    use std::io;
    use std::mem::size_of;

    pub fn process_start_time(pid: u32) -> io::Result<Option<u64>> {
        let Ok(pid) = libc::pid_t::try_from(pid) else {
            return Ok(None);
        };
        // SAFETY: proc_bsdinfo is plain data and zero is a valid initial state.
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let size = size_of::<libc::proc_bsdinfo>() as i32;
        // SAFETY: `info` is valid for `size` bytes.
        let read = unsafe {
            libc::proc_pidinfo(
                pid,
                libc::PROC_PIDTBSDINFO,
                0,
                (&mut info as *mut libc::proc_bsdinfo).cast::<c_void>(),
                size,
            )
        };
        if read == 0 {
            let error = io::Error::last_os_error();
            return if error.raw_os_error() == Some(libc::ESRCH) {
                Ok(None)
            } else {
                Err(error)
            };
        }
        if read != size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incomplete process information",
            ));
        }
        Ok(Some(
            info.pbi_start_tvsec
                .saturating_mul(1_000_000)
                .saturating_add(info.pbi_start_tvusec),
        ))
    }

    pub fn current_process_start_time() -> io::Result<u64> {
        process_start_time(std::process::id())?
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "current process is missing"))
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
mod imp {
    use std::io;

    pub fn process_start_time(_: u32) -> io::Result<Option<u64>> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "process start time is unsupported on this platform",
        ))
    }

    pub fn current_process_start_time() -> io::Result<u64> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "process start time is unsupported on this platform",
        ))
    }
}

pub use imp::{current_process_start_time, process_start_time};
