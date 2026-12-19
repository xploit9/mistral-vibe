//! Bounded reads of local files for previews.

use std::fs;
use std::io::{self, Read};
use std::path::Path;

/// Why a bounded read returned no bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unread {
    NotFound,
    NotFile,
    TooLarge,
    Unreadable,
}

/// Read a regular file of at most `max` bytes, following symlinks only when asked.
pub fn read_regular(path: &Path, max: u64, follow_symlinks: bool) -> io::Result<Vec<u8>> {
    let meta = if follow_symlinks {
        fs::metadata(path)?
    } else {
        fs::symlink_metadata(path)?
    };
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a regular file",
        ));
    }
    if meta.len() > max {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "file exceeds size limit",
        ));
    }
    let file = open(path, follow_symlinks)?;
    if !file.metadata().is_ok_and(|meta| meta.is_file()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a regular file",
        ));
    }
    let mut bytes = Vec::new();
    file.take(max.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "file exceeds size limit",
        ));
    }
    Ok(bytes)
}

/// The bytes of `path` when it is a regular file of at most `max` bytes; a named pipe never blocks, even one swapped in after the check.
pub fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, Unread> {
    read_regular(path, max, true).map_err(|error| match error.kind() {
        io::ErrorKind::NotFound => Unread::NotFound,
        io::ErrorKind::InvalidData => Unread::NotFile,
        io::ErrorKind::InvalidInput => Unread::TooLarge,
        _ => Unread::Unreadable,
    })
}

/// Opened without waiting for a writer, which a regular file never needs.
#[cfg(unix)]
fn open(path: &Path, follow_symlinks: bool) -> io::Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut flags = libc::O_NONBLOCK;
    if !follow_symlinks {
        flags |= libc::O_NOFOLLOW;
    }
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open(path)
}

#[cfg(not(unix))]
fn open(path: &Path, _follow_symlinks: bool) -> io::Result<fs::File> {
    fs::File::open(path)
}
