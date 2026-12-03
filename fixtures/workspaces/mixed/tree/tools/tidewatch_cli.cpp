// tidewatch_cli.cpp
// Command line front end: watch a directory and print each debounced event.
//
//   tidewatch DIR [--include GLOB]... [--exclude GLOB]... [--quiet-ms N]
//                 [--max-wait-ms N] [--no-recursive] [--json] [--duration-ms N]
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "tidewatch/tidewatch.hpp"

namespace {

// Set by the signal handler; polled by the main loop.
std::atomic<bool> g_stop{false};

void on_signal(int) { g_stop.store(true); }

// Everything the command line can configure.
struct CliArgs {
    std::string dir;
    tidewatch::WatchOptions opts;
    bool json{false};
    long long duration_ms{0};  // 0 means run until interrupted
    bool help{false};
};

void print_usage(std::FILE* out) {
    std::fputs(
        "usage: tidewatch DIR [options]\n"
        "\n"
        "Watch DIR and print debounced change events, one per line.\n"
        "\n"
        "options:\n"
        "  -i, --include GLOB    only report paths matching GLOB (repeatable)\n"
        "  -x, --exclude GLOB    never report paths matching GLOB (repeatable)\n"
        "      --quiet-ms N      quiet window in milliseconds (default 75)\n"
        "      --max-wait-ms N   longest a busy path is held back (default 1000)\n"
        "      --no-recursive    watch only the top level of DIR\n"
        "      --json            print one JSON object per event\n"
        "      --duration-ms N   exit after N milliseconds instead of waiting for Ctrl-C\n"
        "  -h, --help            show this text\n",
        out);
}

// Parses a non-negative integer argument. Returns false on garbage or overflow.
bool parse_ms(const char* text, long long& out) {
    if (!text || !*text) return false;
    char* end = nullptr;
    const long long v = std::strtoll(text, &end, 10);
    if (*end != '\0' || v < 0 || v > 86400000LL) return false;
    out = v;
    return true;
}

// Parses argv into `args`. On failure prints the reason to stderr and returns false.
bool parse_args(int argc, char** argv, CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];

        // Options that take a value read the next argument and check it exists.
        auto need_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "tidewatch: %s needs a value\n", name);
                return nullptr;
            }
            return argv[++i];
        };

        if (a == "-h" || a == "--help") {
            args.help = true;
        } else if (a == "--json") {
            args.json = true;
        } else if (a == "--no-recursive") {
            args.opts.recursive = false;
        } else if (a == "-i" || a == "--include") {
            const char* v = need_value("--include");
            if (!v) return false;
            args.opts.include.emplace_back(v);
        } else if (a == "-x" || a == "--exclude") {
            const char* v = need_value("--exclude");
            if (!v) return false;
            args.opts.exclude.emplace_back(v);
        } else if (a == "--quiet-ms" || a == "--max-wait-ms" || a == "--duration-ms") {
            const char* v = need_value(a.c_str());
            long long ms = 0;
            if (!v || !parse_ms(v, ms)) {
                std::fprintf(stderr, "tidewatch: %s needs a number of milliseconds\n", a.c_str());
                return false;
            }
            if (a == "--quiet-ms") args.opts.quiet_window = std::chrono::milliseconds{ms};
            else if (a == "--max-wait-ms") args.opts.max_wait = std::chrono::milliseconds{ms};
            else args.duration_ms = ms;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "tidewatch: unknown option %s\n", a.c_str());
            return false;
        } else if (args.dir.empty()) {
            args.dir = a;
        } else {
            std::fprintf(stderr, "tidewatch: only one directory may be given\n");
            return false;
        }
    }

    // A directory is mandatory unless the user only asked for help.
    if (!args.help && args.dir.empty()) {
        std::fprintf(stderr, "tidewatch: missing DIR\n");
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    CliArgs args;
    if (!parse_args(argc, argv, args)) {
        print_usage(stderr);
        return 2;
    }
    if (args.help) {
        print_usage(stdout);
        return 0;
    }

    // Keep max_wait at least as large as a user-supplied quiet window.
    if (args.opts.max_wait < args.opts.quiet_window) args.opts.max_wait = args.opts.quiet_window;

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    // The callback runs on the watcher thread; stdout writes are line buffered
    // by hand so output from different batches never interleaves mid-line.
    const bool json = args.json;
    tidewatch::Watcher watcher;
    const tidewatch::Error err = watcher.start(
        args.dir, args.opts, [json](const std::vector<tidewatch::Event>& batch) {
            for (const tidewatch::Event& ev : batch) {
                const std::string line =
                    json ? tidewatch::event_to_json(ev) : tidewatch::format_event(ev);
                std::fputs(line.c_str(), stdout);
                std::fputc('\n', stdout);
            }
            std::fflush(stdout);
        });
    if (err) {
        std::fprintf(stderr, "tidewatch: %s\n", err.describe().c_str());
        return 1;
    }
    std::fprintf(stderr, "tidewatch: watching %s with the %s backend\n", args.dir.c_str(),
                 watcher.backend_name().c_str());

    // Sleep in short slices so Ctrl-C and --duration-ms are both responsive.
    const auto started = std::chrono::steady_clock::now();
    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds{50});
        if (args.duration_ms > 0 &&
            std::chrono::steady_clock::now() - started >=
                std::chrono::milliseconds{args.duration_ms}) {
            break;
        }
    }

    watcher.stop();
    return 0;
}
