# Backends

Each backend implements `platform::Backend` (see `src/platform/backend.hpp`) and
is created through `platform::make_backend()` in `src/platform/backend_factory.cpp`.

| OS | Backend | Source | Recursion |
|---|---|---|---|
| Windows | `win32` | `win32_backend.cpp` | one handle, kernel recursion |
| Linux | `inotify` | `inotify_backend.cpp` | one watch per directory |
| macOS | `fsevents`, then `kqueue` | `fsevents_backend.cpp`, `kqueue_backend.cpp` | stream per tree / snapshot diff |

## Windows

The backend opens the root with `FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED`
and issues `ReadDirectoryChangesW` with a 64 KiB buffer. The notify filter
combines file name, directory name, last write, size and creation changes.

Renames arrive as an `OLD_NAME` record followed by a `NEW_NAME` record; the
backend pairs them into one `renamed` event. A completion with zero bytes means
the kernel buffer overflowed and is reported as `overflow`.

Long paths work as long as the process manifest opts in to long path support.

## Linux

inotify watches one directory at a time. The backend walks the tree at start,
adds a watch per directory, and adds watches for new directories as they appear.
Events are read with `read(2)` on a non-blocking descriptor in chunks of 4096
bytes, set by `kReadBufferBytes` in `inotify_backend.cpp`.

The watch mask is `IN_CREATE | IN_DELETE | IN_MODIFY | IN_CLOSE_WRITE |
IN_MOVED_FROM | IN_MOVED_TO | IN_DELETE_SELF | IN_MOVE_SELF`. A move inside the
tree is paired by the inotify cookie; if the destination never shows up within
50 ms the source is reported as `removed`.

Limits to know about:

- `fs.inotify.max_user_watches` caps the number of directories. When it is hit,
  `start()` fails with `Errc::limit_reached` and a message naming the setting.
- `fs.inotify.max_queued_events` caps the kernel queue. When it overflows the
  backend emits an `overflow` event and the caller should rescan.

## macOS

`FSEventsBackend` creates one stream for the whole tree with per-file events and
a latency of 50 ms. FSEvents does not pair renames, so a rename is reported as
`created` when the path exists afterwards and `removed` when it does not.

If FSEvents cannot start (stream creation fails, or the process is sandboxed
away from the volume) `FallbackBackend` in `backend_factory.cpp` stops the
primary and starts the kqueue backend instead. `Watcher::backend_name()` then
returns `kqueue`.

The kqueue backend opens up to 192 descriptors (`kMaxOpenFds`), directories
first, and rescans the tree after every wakeup, diffing modification times and
sizes against its previous snapshot.

## Adding a backend

1. Implement `platform::Backend` in `src/platform/<name>_backend.cpp`, guarded by
   the platform macro.
2. Declare a `make_<name>_backend()` factory in `backend.hpp`.
3. Select it in `backend_factory.cpp` and in `src/platform/CMakeLists.txt`.
4. Document the quirks on this page.
