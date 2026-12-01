// tidewatch/watcher.hpp
// The public entry point: watch one directory and receive debounced batches.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "tidewatch/error.hpp"
#include "tidewatch/event.hpp"
#include "tidewatch/options.hpp"

namespace tidewatch {

// Receives a batch of debounced events. Called on the watcher's own thread, so
// it must not block for long and must not call stop() on the same Watcher.
using EventCallback = std::function<void(const std::vector<Event>&)>;

class Watcher {
public:
    Watcher();
    ~Watcher();

    // A Watcher owns a thread and OS handles, so it can be neither copied nor moved.
    Watcher(const Watcher&) = delete;
    Watcher& operator=(const Watcher&) = delete;

    // Starts watching `root`. Returns a failure when the root is missing, is
    // not a directory, the callback is empty, the options are invalid, or the
    // OS backend cannot start. Calling start() on a running watcher fails with
    // Errc::already_running.
    Error start(std::string_view root, const WatchOptions& opts, EventCallback callback);

    // Stops the backend, delivers anything still pending, and joins the thread.
    // Safe to call on an idle watcher and safe to call twice.
    void stop();

    bool running() const noexcept;

    // Name of the backend in use ("inotify", "win32", "fsevents", "kqueue"), or
    // an empty string while idle.
    std::string backend_name() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tidewatch
