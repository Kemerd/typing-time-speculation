# tidewatch

tidewatch is a small C++20 library that watches a directory tree and delivers
**debounced** file-change events. An editor save that touches a file six times in
ten milliseconds becomes one `modified` event, not six.

It has no dependencies beyond the standard library and the operating system.

## Features

- One backend per OS: `ReadDirectoryChangesW` on Windows, `inotify` on Linux,
  `FSEvents` on macOS with a `kqueue` fallback when FSEvents cannot start.
- A debouncer that merges bursts per path and still guarantees delivery for
  paths that never go quiet (`max_wait`).
- Shell-style globs (`*`, `?`, `[a-z]`, `**`) for include and exclude filters.
- A command line tool, `tidewatch`, that prints events as text or JSON.
- Unit tests on a tiny header-only helper (`tests/mini_test.hpp`).

## Quick start

```cpp
#include <iostream>
#include <thread>

#include "tidewatch/tidewatch.hpp"

int main() {
    tidewatch::WatchOptions opts;
    opts.include = {"**/*.cpp", "**/*.hpp"};
    opts.exclude = {"build/**"};

    tidewatch::Watcher watcher;
    auto err = watcher.start("src", opts, [](const std::vector<tidewatch::Event>& batch) {
        for (const auto& ev : batch) std::cout << tidewatch::format_event(ev) << "\n";
    });
    if (err) {
        std::cerr << err.describe() << "\n";
        return 1;
    }
    std::this_thread::sleep_for(std::chrono::minutes(10));
}
```

## Building

The presets pick Ninja and the compiler for each platform:

```
cmake --preset linux-gcc        # or windows-msvc, macos-clang
cmake --build --preset linux-gcc
ctest --preset linux-gcc
```

Useful options: `-DTIDEWATCH_BUILD_TESTS=OFF`, `-DTIDEWATCH_BUILD_TOOLS=OFF`,
`-DTIDEWATCH_BUILD_SHARED=ON`.

## Command line

```
tidewatch DIR [--include GLOB] [--exclude GLOB] [--quiet-ms N]
              [--max-wait-ms N] [--no-recursive] [--json] [--duration-ms N]
```

`--include` and `--exclude` may be repeated. With `--json` every event is one JSON
object per line, which is easy to pipe into `jq`.

## Layout

| Path | What lives there |
|---|---|
| `include/tidewatch/` | Public headers. `tidewatch.hpp` pulls in everything. |
| `src/` | Core: events, debouncer, glob filter, watcher. |
| `src/platform/` | One backend per OS plus the factory and the event queue. |
| `tools/` | The `tidewatch` command line tool. |
| `tests/` | Unit tests and sample data. |
| `docs/` | `design.md` and `backends.md`. |

## Defaults

All defaults are declared in `include/tidewatch/options.hpp`: a 75 ms quiet
window, a 1000 ms `max_wait`, and room for 4096 pending paths.

## Changelog

### 0.4.0

- Debouncer: `max_wait` is measured from the first event of a burst, so a late
  poll can no longer hold a busy path back.
- Glob: `**` now matches zero directories, so `src/**/x.cpp` matches `src/x.cpp`.
- Linux CI gained a burst smoke test that fails on any `overflow` event.

### 0.3.0

- macOS: FSEvents backend with an automatic kqueue fallback.
- `tidewatch --json` output.

### 0.2.0

- Windows backend and the first public `Watcher` API.

## License

MIT licensed.
