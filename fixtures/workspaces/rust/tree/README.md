# quillkv

An embedded, log-structured key-value store in safe Rust. No dependencies beyond
`std`, a few thousand lines, and a design you can read in an afternoon.

- Durable writes through a write-ahead log
- Sorted, immutable tables with prefix-compressed blocks and bloom filters
- Leveled compaction with a manifest for crash-safe recovery
- A small command line tool for poking at a database

## Workspace layout

| Path                    | What it is                                          |
|-------------------------|-----------------------------------------------------|
| `crates/quillkv-core`   | The storage engine library                          |
| `crates/quillkv-cli`    | The `quillkv` command line binary                   |
| `docs/DESIGN.md`        | How the engine works and why its constants are set  |
| `docs/notes/`           | Captured traces and working notes                   |

## Using the library

```rust
use quillkv_core::{Db, Options, WriteBatch};

fn main() -> quillkv_core::Result<()> {
    let db = Db::open("./my-data", Options::default())?;

    db.put(b"language", b"rust")?;
    assert_eq!(db.get(b"language")?, Some(b"rust".to_vec()));

    // Batches are atomic: all of them or none after a crash.
    let mut batch = WriteBatch::new();
    batch.put(b"a", b"1")?;
    batch.delete(b"language")?;
    db.write(&batch)?;

    for (key, value) in db.scan(None, None, 10)? {
        println!("{:?} => {:?}", key, value);
    }
    db.close()
}
```

## Using the command line

```text
$ quillkv --db ./demo put colour teal
ok
$ quillkv --db ./demo get colour
teal
$ quillkv --db ./demo fill 100000 --value-bytes 64
wrote 100000 keys
$ quillkv --db ./demo stats
last_seq: 100001
memtable_bytes: 0
files: 3
L0: 3 files, 6291456 bytes
```

`stats` prints the sequence number, the memtable size, the total table count and
one line for every level that holds files, so you can watch data move down the
tree after `compact`. Run `quillkv --help` for every command.

## Building and testing

```text
cargo build --release
cargo test --workspace
cargo bench -p quillkv-core --bench write_path
cargo bench -p quillkv-core --bench bloom_probe
```

The toolchain is pinned in `rust-toolchain.toml` (1.74.0).

## Status

Version 0.4.0. The on-disk format is identified by the table magic `QUILLKV1`;
any format change bumps it. Only one process may open a database directory.

## Licence

MIT.
