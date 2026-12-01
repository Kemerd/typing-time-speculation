//! Write-ahead log.
//!
//! Every accepted write batch is appended here before it touches the memtable,
//! so a crash loses nothing that was acknowledged (with `sync_wal` on) or at
//! most the unsynced tail (with it off). The manifest reuses this framing too.
//!
//! Record layout, all integers little endian:
//!
//! ```text
//! +-----------+-----------+------+---------------+
//! | crc32 (4) | length(4) | kind | payload bytes |
//! +-----------+-----------+------+---------------+
//! ```
//!
//! The CRC is masked and covers the kind byte plus the payload.

use crate::coding::{get_fixed32, put_fixed32};
use crate::crc::{crc32_extend, mask, unmask};
use crate::error::{Error, Result};
use crate::options::WAL_HEADER_LEN;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// The only record kind today: the payload is stored whole in one record.
const KIND_FULL: u8 = 1;

/// Name of the log file with the given number, e.g. `000007.log`.
pub fn file_name(number: u64) -> String {
    format!("{:06}.log", number)
}

/// Appends framed records to one log file.
pub struct WalWriter {
    file: BufWriter<File>,
    path: PathBuf,
    bytes: u64,
    sync_each: bool,
}

impl WalWriter {
    /// Creates (or truncates) the log at `path`.
    ///
    /// When `sync_each` is true every [`append`](Self::append) is followed by an
    /// fsync, which is what makes an acknowledged write durable.
    pub fn create(path: &Path, sync_each: bool) -> Result<WalWriter> {
        let file = OpenOptions::new().create(true).write(true).truncate(true).open(path)?;
        Ok(WalWriter {
            file: BufWriter::new(file),
            path: path.to_path_buf(),
            bytes: 0,
            sync_each,
        })
    }

    /// Writes one record. The record is flushed to the OS before returning.
    pub fn append(&mut self, payload: &[u8]) -> Result<()> {
        if payload.len() > u32::MAX as usize {
            return Err(Error::invalid("wal payload larger than 4 GiB"));
        }
        // The CRC covers the kind byte followed by the payload.
        let crc = mask(crc32_extend(crc32_extend(0, &[KIND_FULL]), payload));
        let mut header = Vec::with_capacity(WAL_HEADER_LEN);
        put_fixed32(&mut header, crc);
        put_fixed32(&mut header, payload.len() as u32);
        header.push(KIND_FULL);

        self.file.write_all(&header)?;
        self.file.write_all(payload)?;
        self.file.flush()?;
        self.bytes += (header.len() + payload.len()) as u64;
        if self.sync_each {
            self.sync()?;
        }
        Ok(())
    }

    /// Forces everything written so far onto stable storage.
    pub fn sync(&mut self) -> Result<()> {
        self.file.flush()?;
        self.file.get_ref().sync_data()?;
        Ok(())
    }

    /// Total bytes appended through this writer.
    pub fn bytes_written(&self) -> u64 {
        self.bytes
    }

    /// Path of the underlying file.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Reads every intact record from the log at `path`.
///
/// A record that is cut short or fails its checksum is treated as the torn
/// tail of a crashed write when it is the last thing in the file: replay stops
/// there and returns what came before. The same damage in the middle of the
/// file, with more bytes after it, is real corruption and is an error.
pub fn read_all(path: &Path) -> Result<Vec<Vec<u8>>> {
    let data = fs::read(path)?;
    let mut records = Vec::new();
    let mut pos = 0usize;

    while pos < data.len() {
        let remaining = data.len() - pos;
        // Not even a full header left: the writer died mid-header.
        if remaining < WAL_HEADER_LEN {
            break;
        }
        let stored = get_fixed32(&data[pos..]).unwrap_or(0);
        let len = get_fixed32(&data[pos + 4..]).unwrap_or(0) as usize;
        let kind = data[pos + 8];
        let body_start = pos + WAL_HEADER_LEN;

        // The payload runs past the end of the file: torn tail.
        if len > remaining - WAL_HEADER_LEN {
            break;
        }
        let body = &data[body_start..body_start + len];
        let actual = crc32_extend(crc32_extend(0, &[kind]), body);
        if unmask(stored) != actual {
            // A bad checksum on the very last record is a torn write; anywhere
            // else it means the file was damaged after being written.
            if body_start + len == data.len() {
                break;
            }
            return Err(Error::corruption(format!(
                "wal record at offset {} fails its checksum in {}",
                pos,
                path.display()
            )));
        }
        if kind != KIND_FULL {
            return Err(Error::corruption(format!("unknown wal record kind {}", kind)));
        }
        records.push(body.to_vec());
        pos = body_start + len;
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unique scratch file under the system temp dir.
    fn scratch(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("quillkv-wal-{}-{}", std::process::id(), name));
        p
    }

    #[test]
    fn records_round_trip() {
        let path = scratch("roundtrip.log");
        let mut w = WalWriter::create(&path, false).unwrap();
        w.append(b"first").unwrap();
        w.append(b"").unwrap();
        w.append(&vec![7u8; 10_000]).unwrap();
        assert_eq!(w.bytes_written(), (3 * WAL_HEADER_LEN + 5 + 10_000) as u64);
        drop(w);

        let got = read_all(&path).unwrap();
        assert_eq!(got.len(), 3);
        assert_eq!(got[0], b"first");
        assert!(got[1].is_empty());
        assert_eq!(got[2].len(), 10_000);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn truncated_tail_keeps_earlier_records() {
        let path = scratch("torn.log");
        let mut w = WalWriter::create(&path, false).unwrap();
        w.append(b"keep me").unwrap();
        w.append(b"lose me").unwrap();
        drop(w);

        let len = fs::metadata(&path).unwrap().len();
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(len - 3).unwrap();
        drop(f);

        let got = read_all(&path).unwrap();
        assert_eq!(got, vec![b"keep me".to_vec()]);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn damage_in_the_middle_is_corruption() {
        let path = scratch("middle.log");
        let mut w = WalWriter::create(&path, false).unwrap();
        w.append(b"aaaaaaaa").unwrap();
        w.append(b"bbbbbbbb").unwrap();
        drop(w);

        let mut bytes = fs::read(&path).unwrap();
        bytes[WAL_HEADER_LEN] ^= 0xff;
        fs::write(&path, &bytes).unwrap();
        assert!(read_all(&path).unwrap_err().is_corruption());
        let _ = fs::remove_file(&path);
    }
}
