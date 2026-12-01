//! Durable record of the tree shape.
//!
//! The manifest is a log (same framing as the WAL) of [`VersionEdit`]s. Replaying
//! it from the start rebuilds the set of live files, the next free file number,
//! the last sequence number and the oldest WAL that still matters. The tiny
//! `CURRENT` file names the manifest to replay; it is replaced atomically with
//! a rename so a crash never leaves it half written.

use crate::coding::{get_length_prefixed, get_varint64, put_length_prefixed, put_varint64};
use crate::error::{Error, Result};
use crate::types::SeqNo;
use crate::version::FileMeta;
use crate::wal::{self, WalWriter};
use std::fs;
use std::io;
use std::path::Path;

/// Name of the pointer file.
pub const CURRENT_FILE: &str = "CURRENT";

// Field tags inside an encoded edit.
const TAG_LOG_NUMBER: u64 = 1;
const TAG_NEXT_FILE: u64 = 2;
const TAG_LAST_SEQ: u64 = 3;
const TAG_DELETED: u64 = 4;
const TAG_ADDED: u64 = 5;

/// One atomic change to the tree shape.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VersionEdit {
    /// WAL files numbered below this hold only already-flushed data.
    pub log_number: Option<u64>,
    /// Next unused file number.
    pub next_file_number: Option<u64>,
    /// Highest sequence number assigned so far.
    pub last_seq: Option<SeqNo>,
    /// `(level, file number)` pairs removed by this edit.
    pub deleted: Vec<(usize, u64)>,
    /// `(level, metadata)` pairs added by this edit.
    pub added: Vec<(usize, FileMeta)>,
}

impl VersionEdit {
    /// Records that `meta` joins `level`.
    pub fn add_file(&mut self, level: usize, meta: FileMeta) {
        self.added.push((level, meta));
    }

    /// Records that file `number` leaves `level`.
    pub fn delete_file(&mut self, level: usize, number: u64) {
        self.deleted.push((level, number));
    }

    /// Serialises the edit as a sequence of tagged fields.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(n) = self.log_number {
            put_varint64(&mut out, TAG_LOG_NUMBER);
            put_varint64(&mut out, n);
        }
        if let Some(n) = self.next_file_number {
            put_varint64(&mut out, TAG_NEXT_FILE);
            put_varint64(&mut out, n);
        }
        if let Some(s) = self.last_seq {
            put_varint64(&mut out, TAG_LAST_SEQ);
            put_varint64(&mut out, s);
        }
        for &(level, number) in &self.deleted {
            put_varint64(&mut out, TAG_DELETED);
            put_varint64(&mut out, level as u64);
            put_varint64(&mut out, number);
        }
        for (level, meta) in &self.added {
            put_varint64(&mut out, TAG_ADDED);
            put_varint64(&mut out, *level as u64);
            put_varint64(&mut out, meta.number);
            put_varint64(&mut out, meta.size);
            put_varint64(&mut out, meta.entries);
            put_length_prefixed(&mut out, &meta.smallest);
            put_length_prefixed(&mut out, &meta.largest);
        }
        out
    }

    /// Parses an edit, rejecting unknown tags and truncated fields.
    pub fn decode(src: &[u8]) -> Result<VersionEdit> {
        let mut edit = VersionEdit::default();
        let mut pos = 0usize;
        while pos < src.len() {
            let tag = read_varint(src, &mut pos)?;
            match tag {
                TAG_LOG_NUMBER => edit.log_number = Some(read_varint(src, &mut pos)?),
                TAG_NEXT_FILE => edit.next_file_number = Some(read_varint(src, &mut pos)?),
                TAG_LAST_SEQ => edit.last_seq = Some(read_varint(src, &mut pos)?),
                TAG_DELETED => {
                    let level = read_varint(src, &mut pos)? as usize;
                    let number = read_varint(src, &mut pos)?;
                    edit.deleted.push((level, number));
                }
                TAG_ADDED => {
                    let level = read_varint(src, &mut pos)? as usize;
                    let number = read_varint(src, &mut pos)?;
                    let size = read_varint(src, &mut pos)?;
                    let entries = read_varint(src, &mut pos)?;
                    let smallest = read_bytes(src, &mut pos)?;
                    let largest = read_bytes(src, &mut pos)?;
                    edit.added.push((level, FileMeta { number, size, entries, smallest, largest }));
                }
                other => return Err(Error::corruption(format!("unknown manifest tag {}", other))),
            }
        }
        Ok(edit)
    }
}

/// Reads one varint and advances `pos`.
fn read_varint(src: &[u8], pos: &mut usize) -> Result<u64> {
    let (v, used) = get_varint64(&src[*pos..])
        .ok_or_else(|| Error::corruption("truncated varint in manifest edit"))?;
    *pos += used;
    Ok(v)
}

/// Reads one length-prefixed byte string and advances `pos`.
fn read_bytes(src: &[u8], pos: &mut usize) -> Result<Vec<u8>> {
    let (bytes, used) = get_length_prefixed(&src[*pos..])
        .ok_or_else(|| Error::corruption("truncated key in manifest edit"))?;
    *pos += used;
    Ok(bytes.to_vec())
}

/// Name of the manifest with the given number, e.g. `MANIFEST-000003`.
pub fn manifest_file_name(number: u64) -> String {
    format!("MANIFEST-{:06}", number)
}

/// Appends edits to one manifest file, syncing after each.
pub struct ManifestWriter {
    log: WalWriter,
    number: u64,
}

impl ManifestWriter {
    /// Creates `MANIFEST-<number>` inside `dir`.
    pub fn create(dir: &Path, number: u64) -> Result<ManifestWriter> {
        let path = dir.join(manifest_file_name(number));
        // Manifest records are rare and critical, so always fsync them.
        Ok(ManifestWriter { log: WalWriter::create(&path, true)?, number })
    }

    /// Appends one edit durably.
    pub fn log_edit(&mut self, edit: &VersionEdit) -> Result<()> {
        self.log.append(&edit.encode())
    }

    /// File number of this manifest.
    pub fn number(&self) -> u64 {
        self.number
    }
}

/// Points `CURRENT` at `manifest_name` using write-temp-then-rename.
pub fn set_current(dir: &Path, manifest_name: &str) -> Result<()> {
    let tmp = dir.join("CURRENT.tmp");
    fs::write(&tmp, format!("{}\n", manifest_name))?;
    fs::rename(&tmp, dir.join(CURRENT_FILE))?;
    Ok(())
}

/// Returns the manifest name stored in `CURRENT`, or `None` for a new database.
pub fn read_current(dir: &Path) -> Result<Option<String>> {
    match fs::read_to_string(dir.join(CURRENT_FILE)) {
        Ok(text) => {
            let name = text.trim().to_string();
            if name.is_empty() {
                return Err(Error::corruption("CURRENT file is empty"));
            }
            Ok(Some(name))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Decodes every edit stored in the manifest at `path`.
pub fn read_edits(path: &Path) -> Result<Vec<VersionEdit>> {
    wal::read_all(path)?.iter().map(|rec| VersionEdit::decode(rec)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_edit() -> VersionEdit {
        let mut e = VersionEdit::default();
        e.log_number = Some(12);
        e.next_file_number = Some(40);
        e.last_seq = Some(9_000_001);
        e.delete_file(0, 7);
        e.delete_file(1, 8);
        e.add_file(
            2,
            FileMeta {
                number: 31,
                size: 2_097_152,
                entries: 12_345,
                smallest: b"aaaa\x01\0\0\0\0\0\0\0".to_vec(),
                largest: b"zzzz\x01\0\0\0\0\0\0\0".to_vec(),
            },
        );
        e
    }

    #[test]
    fn edits_round_trip() {
        let e = sample_edit();
        assert_eq!(VersionEdit::decode(&e.encode()).unwrap(), e);
    }

    #[test]
    fn unknown_tags_and_truncation_are_rejected() {
        assert!(VersionEdit::decode(&[99, 1]).is_err());
        let enc = sample_edit().encode();
        assert!(VersionEdit::decode(&enc[..enc.len() - 3]).is_err());
    }

    #[test]
    fn manifest_names_are_padded() {
        assert_eq!(manifest_file_name(3), "MANIFEST-000003");
    }

    #[test]
    fn current_pointer_round_trips() {
        let mut dir = std::env::temp_dir();
        dir.push(format!("quillkv-manifest-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(read_current(&dir).unwrap(), None);
        set_current(&dir, "MANIFEST-000005").unwrap();
        assert_eq!(read_current(&dir).unwrap().as_deref(), Some("MANIFEST-000005"));
        let _ = fs::remove_dir_all(&dir);
    }
}
