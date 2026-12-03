# Release notes

These notes are written for people who use tidewatch, not for people who work
on it. Each release says what you will notice, what you have to change, and
what we got wrong last time. The terse list of changes is in the README.

## 0.3.0

macOS joins Windows and Linux. The library uses the system's own change stream
and falls back to an older interface by itself when the stream cannot be
started, which mostly concerns sandboxed applications. You can ask a running
watcher which of the two it is using.

One thing is different on macOS and will stay different: a rename is reported
as a removal and a creation, not as one event. The system does not tell us that
the two belong together. The handbook has a chapter on what each platform can
and cannot report; read it before you promise a feature that depends on
renames.

The command line tool learned `--json`, one object per line.

Nothing to change in your code.

## 0.2.0

The first release with a public interface: `Watcher`, `WatchOptions` and the
`Event` type. Windows is supported beside Linux.

If you copied the watcher out of our documentation tool before this release,
which several projects did, the callback now receives a batch of events instead
of one. Change the signature and loop over the batch. It is the only breaking
change we have made, and we intend it to stay the only one.

## How we number releases

The second number goes up when you might notice a difference in behaviour, the
third when you should not. We will not reach 1.0.0 until the three timers and
limits have gone a year without a change to their meaning, because that is the
part of the library that programs come to depend on without knowing it.
