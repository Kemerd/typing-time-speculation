// tidewatch/error.hpp
// A small error value used across the public API. The library never throws
// across its boundary; fallible calls return an Error that is falsy on success.
#pragma once

#include <string>
#include <utility>

namespace tidewatch {

// Machine readable reason for a failure.
enum class Errc {
    ok = 0,
    invalid_argument,  // a path, glob or option was malformed
    not_found,         // the watch root does not exist
    not_a_directory,   // the watch root exists but is not a directory
    backend_failure,   // the operating system refused the watch
    already_running,   // start() was called twice
    not_running,       // stop() or a query on an idle watcher
    limit_reached      // an OS limit such as inotify watches was hit
};

// Returns a stable lowercase name for an error code, for logs and the CLI.
inline const char* to_string(Errc code) noexcept {
    switch (code) {
        case Errc::ok: return "ok";
        case Errc::invalid_argument: return "invalid_argument";
        case Errc::not_found: return "not_found";
        case Errc::not_a_directory: return "not_a_directory";
        case Errc::backend_failure: return "backend_failure";
        case Errc::already_running: return "already_running";
        case Errc::not_running: return "not_running";
        case Errc::limit_reached: return "limit_reached";
    }
    return "unknown";
}

// An error code plus a human readable message. Default constructed means success.
class Error {
public:
    Error() = default;
    Error(Errc code, std::string message) : code_(code), message_(std::move(message)) {}

    // True when this value describes a failure, so `if (err) { ... }` reads naturally.
    explicit operator bool() const noexcept { return code_ != Errc::ok; }

    Errc code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }

    // "code: message" for display; empty string on success.
    std::string describe() const {
        if (code_ == Errc::ok) return {};
        return std::string(to_string(code_)) + ": " + message_;
    }

private:
    Errc code_{Errc::ok};
    std::string message_;
};

}  // namespace tidewatch
