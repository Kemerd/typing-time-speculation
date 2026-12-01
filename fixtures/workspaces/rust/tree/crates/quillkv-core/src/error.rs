//! Error type shared by every module of the engine.
//!
//! The engine never panics on bad input or bad bytes on disk. Anything that can
//! go wrong is reported through [`Error`], and callers decide whether the
//! failure is fatal.

use std::fmt;
use std::io;

/// Everything that can go wrong inside quillkv.
#[derive(Debug)]
pub enum Error {
    /// An operating system level I/O failure (open, read, write, rename...).
    Io(io::Error),
    /// Bytes on disk do not match what the format says they must be.
    Corruption(String),
    /// The caller passed something the engine refuses to store or read.
    InvalidArgument(String),
    /// A named resource (database directory, table file) does not exist.
    NotFound(String),
    /// The database handle was used after `close`.
    Closed,
}

/// Convenience alias used by every fallible function in the crate.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Builds a [`Error::Corruption`] from anything printable.
    pub fn corruption(msg: impl Into<String>) -> Error {
        Error::Corruption(msg.into())
    }

    /// Builds an [`Error::InvalidArgument`] from anything printable.
    pub fn invalid(msg: impl Into<String>) -> Error {
        Error::InvalidArgument(msg.into())
    }

    /// True when the error means the on-disk data cannot be trusted.
    pub fn is_corruption(&self) -> bool {
        matches!(self, Error::Corruption(_))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {}", e),
            Error::Corruption(m) => write!(f, "corruption: {}", m),
            Error::InvalidArgument(m) => write!(f, "invalid argument: {}", m),
            Error::NotFound(m) => write!(f, "not found: {}", m),
            Error::Closed => write!(f, "database is closed"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_prefixes_the_variant() {
        assert_eq!(Error::corruption("bad block").to_string(), "corruption: bad block");
        assert_eq!(Error::Closed.to_string(), "database is closed");
    }

    #[test]
    fn io_errors_keep_their_source() {
        let e: Error = io::Error::new(io::ErrorKind::Other, "disk gone").into();
        assert!(std::error::Error::source(&e).is_some());
        assert!(!e.is_corruption());
    }
}
