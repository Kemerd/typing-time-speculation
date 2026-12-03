# 1. Getting started

This chapter takes you from an empty folder to a program that prints a line
every time a file changes. It assumes you can build a C++20 project with CMake
and nothing else. If you only want to see events scroll past, skip to the
section on the command line tool; it needs no code at all.

## What you are about to build

A watcher is a small promise: tell me which folder you care about, and I will
call you back when something in it has changed and has stopped changing. The
second half of that sentence is the whole reason this library exists. Operating
systems are eager. They report a save while the editor is still halfway through
it, and then report it again, and again. tidewatch waits until the file has been
quiet for a moment and then tells you once.

You do not have to understand how it waits in order to use it. You do have to
decide what "a moment" means for your program, and chapter 3 is about that. For
now the defaults are fine.

## Building the library

Clone the repository and pick the preset for your platform. The presets choose
the generator and the compiler, so there is nothing to configure by hand:

```
cmake --preset linux-gcc
cmake --build --preset linux-gcc
ctest --preset linux-gcc
```

On Windows the preset is `windows-msvc`, on macOS `macos-clang`. The first build
takes well under a minute on a laptop. If the tests pass, the library works on
your machine; they exercise the debouncer and the glob filter, which are the two
parts that behave the same everywhere.

If you are adding tidewatch to a project of your own, the simplest route is
`add_subdirectory` and a link against the `tidewatch` target. Turn the extras
off when you do, so your build does not carry our tests and our tool:
`-DTIDEWATCH_BUILD_TESTS=OFF -DTIDEWATCH_BUILD_TOOLS=OFF`.

## Your first watcher

Include the umbrella header, fill in a `WatchOptions`, and hand `Watcher::start`
a folder and a callback:

```cpp
#include <iostream>
#include "tidewatch/tidewatch.hpp"

int main() {
    tidewatch::WatchOptions opts;
    opts.include = {"**/*.md"};

    tidewatch::Watcher watcher;
    auto err = watcher.start("notes", opts, [](const std::vector<tidewatch::Event>& batch) {
        for (const auto& ev : batch) std::cout << tidewatch::format_event(ev) << "\n";
    });
    if (err) {
        std::cerr << err.describe() << "\n";
        return 1;
    }
    std::cin.get();
}
```

Three things in this small program are worth a second look.

The callback receives a batch, not a single event. When several files settle at
the same time you get them together, which is what a build tool or a sync job
wants: one pass over everything that changed.

`start` does not throw. It returns an error object that is true when something
went wrong, and `describe()` turns it into a sentence you can show a person.
Nothing in the public interface throws, and an exception that escapes your
callback is swallowed, so a bug in a handler cannot stop delivery.

The callback runs on the watcher's own thread, not on yours. Keep it short, and
do not call `stop()` from inside it; the watcher would be waiting for itself.

## The command line tool

The repository also builds a program called `tidewatch`. It is the quickest way
to learn what your editor, your compiler or your sync client really does to a
folder:

```
tidewatch DIR [--include GLOB] [--exclude GLOB] [--quiet-ms N]
              [--max-wait-ms N] [--no-recursive] [--json] [--duration-ms N]
```

Point it at a folder, save a file, and read what comes out. `--include` and
`--exclude` take the same patterns as the library and may be repeated.
`--quiet-ms` and `--max-wait-ms` set the two debounce timers for this run, which
makes the tool a cheap way to try a setting before you put it in code.
`--no-recursive` watches the folder itself and nothing below it. `--json` prints
one object per line for other programs to read, and `--duration-ms` makes the
tool exit by itself after a while, which is handy in scripts.

## Where to go next

If the events you see are not the ones you expected, chapter 2 explains what
each operating system can and cannot tell us. If there are too many of them or
they arrive too late, chapter 3 is about the two timers. Chapter 4 covers the
filter patterns, and chapter 5 is where to look when nothing arrives at all.
