# quillkv design notes

quillkv is a small log-structured merge tree (LSM tree) written in safe Rust with
no dependencies outside `std`. This document explains how the pieces fit together
and why the numbers in `crates/quillkv-core/src/options.rs` are what they are.

## Goals and non-goals

Goals:

- Durable writes: an acknowledged write survives a process crash.
- Fast sequential and random writes, reads that touch at most one data block per
  table, and a small, auditable code base.
- Crash recovery that never needs a repair tool.

Non-goals:

- Multi-process access. One process owns a database directory at a time and
  there is no lock file.
- Snapshots held by callers. Reads always see the latest committed sequence.
- Compression. Blocks are stored raw (the trailer reserves a type byte for it).

## Files in a database directory

| File             | Purpose                                                        |
|------------------|----------------------------------------------------------------|
| `CURRENT`        | Name of the live manifest, replaced atomically by rename       |
| `MANIFEST-NNNNNN`| Log of version edits describing which tables exist per level   |
| `NNNNNN.log`     | Write-ahead log for the memtable that is being filled          |
| `NNNNNN.sst`     | Immutable sorted table                                         |

All numbers come from one counter, so a file number is never reused.

## Write path

1. The batch is encoded as a single record and appended to the WAL (`wal.rs`).
   With `sync_wal` set the append is followed by an fsync.
2. Each operation receives the next sequence number and is inserted into the
   memtable (`memtable.rs`), a `BTreeMap` keyed by internal key.
3. When the memtable reaches `DEFAULT_WRITE_BUFFER_BYTES` (4 MiB) it is written
   to a new level-0 table, the WAL is rotated and the manifest records the new
   log number, after which older logs are deleted.
4. The flush may leave level 0 over its trigger, in which case compactions run
   before the write returns (see below).

### WAL record format

```text
crc32 (4)  length (4)  kind (1)  payload
```

The header is `WAL_HEADER_LEN` = 9 bytes. The CRC is masked and covers the kind byte
and the payload. Replay stops quietly at a record that is cut short or fails its
checksum when that record is the last one in the file, because that is what a
crash in the middle of an append looks like. The same damage followed by more
data is reported as corruption.

## Internal keys

Every record is stored under an internal key: the user key, a 56-bit sequence
number and a one byte kind (put or delete), packed into an 8 byte little-endian
trailer. Internal keys sort by user key ascending, then by sequence number
descending, so a scan meets the newest version of a key first and can discard
the rest.

## Tables (SSTables)

A table is a sequence of data blocks followed by a filter block, an index block
and a fixed footer.

- Data blocks target `BLOCK_SIZE` = 4096 bytes and use prefix compression with a
  restart point every 16 entries (`BLOCK_RESTART_INTERVAL`). Readers binary
  search the restart array and scan at most 16 entries.
- Every block is followed by a 5 byte trailer: a compression type (always 0) and
  a masked CRC.
- The index block maps the last key of each data block to that block's handle.
- The footer is 40 bytes: filter offset and size, index offset and size, then the
  magic number `0x5155494c4c4b5631`, which spells `QUILLKV1`. `Table::open`
  refuses a file whose magic does not match with the error `bad table magic`.

A point lookup therefore costs one filter probe, one index search and, when the
filter does not rule the key out, one data block read.

## Bloom filters

Each table carries one filter over its user keys, built with double hashing.

- The budget is `BLOOM_BITS_PER_KEY` = 10 bits per key, which gives a false
  positive rate of roughly 1% with 6 probes per lookup.
- The probe count is `bits_per_key * ln 2`, rounded down and clamped to the range
  1 to 30. It is stored in the last byte of the filter, so a reader accepts
  filters built with any budget and treats a count above 30 as "cannot rule
  the key out".
- Tables written with `bloom_bits_per_key = 0` have an empty filter block and are
  always read through the index.

## Levels and compaction

The tree has `NUM_LEVELS` = 7 levels. Level 0 receives flushes directly, so its
files may overlap in key range. Every deeper level is one sorted run of
non-overlapping files.

- Level 0 is compacted when it holds `L0_COMPACTION_TRIGGER` (4 files). All of
  its files go into level 1 together with the level-1 files they overlap.
- Level 1 may hold `L1_MAX_BYTES` = 10 MiB. Each deeper level may hold
  `LEVEL_SIZE_MULTIPLIER` = 10 times the level above it.
- The level with the highest score (file count over trigger for level 0, bytes
  over budget for the others) is compacted first. For levels 1 and deeper the
  biggest file is chosen.
- A file with nothing to merge against is moved down a level without being
  rewritten (a trivial move).
- Output files are cut at `TARGET_FILE_BYTES` = 2 MiB, always between two user
  keys so a key never straddles two files of one level.
- While merging, an entry is dropped when a newer version of the same key is
  already visible to every reader, and a tombstone is dropped when no deeper
  level could hold an older value for its key.

At most `max_compactions_per_write` jobs run after one flush (16 by default),
which bounds the latency a single unlucky write can see.

## Manifest and recovery

The manifest is a log of `VersionEdit` records using the WAL framing. Opening a
database replays it to rebuild the tree shape, then writes a fresh manifest that
starts with one snapshot edit and points `CURRENT` at it. Afterwards every WAL
numbered at or above the manifest's log number is replayed into a memtable, which
is flushed immediately so the database starts with an empty log. Files that no
version references (leftovers of a crashed compaction) are deleted.

## Concurrency

One mutex protects the memtable, the WAL and the version set. Writers, flushes and
compactions run under it. Readers take it only to clone the current memtable and
version, then search without it. If a compaction deletes a table between that
clone and the file open, the read retries against the newer version.
