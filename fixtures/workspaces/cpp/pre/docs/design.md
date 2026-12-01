# tidewatch design notes

This page explains how the pieces fit together and why they are shaped the way
they are. For the per-OS details see [backends.md](backends.md).

## Data flow

```
OS notification
   |  backend thread (one per Watcher)
   v
EventQueue            bounded; a full queue becomes one overflow marker
   |  watcher thread
   v
PathFilter            relative path must pass include/exclude globs
   v
Debouncer             one entry per path, merged by merge_kinds()
   v
EventCallback         receives a std::vector<Event> per poll
```

The backend never filters or debounces. It only translates what the kernel says
into `tidewatch::Event` values. Everything portable lives in the watcher thread,
which is why a new platform needs a single new file and a line in the factory.

## Threads

A `Watcher` owns two threads: the backend's own thread (or dispatch queue on
macOS) and the watcher thread that runs `Watcher::Impl::pump()`. The user
callback runs on the watcher thread. Calling `stop()` from inside the callback
would join the thread from itself, so the API forbids it.

## Debouncing

Debouncing is per path. The first raw event for a path creates an entry; later
events for the same path are merged into it. An entry is delivered once the path
has been quiet for the quiet window (75 ms by default). A path that never goes
quiet is delivered anyway once max_wait (one second by default) has passed
between its first and its last event.

The watcher thread sleeps until the next deadline and polls the debouncer. If
more than max_pending distinct paths wait at once, the debouncer drops them and
reports one overflow event instead.

## Globs

`Glob::compile` splits a pattern on `/` into segments. A segment is either
`**` or a wildcard pattern for one path component. Matching is recursive over
the segment list; `**` tries every possible length, including zero. Excludes win
over includes, and an empty include list accepts everything.

Paths are matched relative to the watch root with `/` separators, so the same
pattern works on every platform.

## Error handling

The public API never throws. `Watcher::start` returns an `Error` that converts to
`true` on failure. Exceptions thrown by the user callback are swallowed so one
bad handler cannot kill delivery.

## Decision log

- 2026-10-12: events carry absolute paths with `/` separators on every OS.
- 2026-10-27: inotify gets one watch per directory; recursion is ours, not the kernel's.
- 2026-11-09: keep kqueue as a fallback behind FSEvents instead of dropping
  macOS 10.x style polling entirely.
- 2026-11-17: the debouncer owns no clock; callers pass `now` to `poll()`.
