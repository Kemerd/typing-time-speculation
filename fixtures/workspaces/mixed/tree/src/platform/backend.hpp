// platform/backend.hpp (private)
// The contract every operating-system backend implements. A backend turns OS
// notifications into tidewatch::Event values and hands them to a sink from its
// own thread. It does no filtering and no debouncing; Watcher does both.
#pragma once

#include <functional>
#include <memory>
#include <string>

#include "tidewatch/error.hpp"
#include "tidewatch/event.hpp"

namespace tidewatch::platform {

// Called from the backend thread for every raw event. Must be cheap and must
// not throw.
using EventSink = std::function<void(Event&&)>;

// What a backend needs to know to start.
struct BackendConfig {
    std::string root;  // absolute, '/'-separated, no trailing slash
    bool recursive{true};
    bool follow_symlinks{false};
};

class Backend {
public:
    virtual ~Backend() = default;

    // Begins delivering events to `sink`. Returns once the OS watch is armed
    // (so changes made right after start() returns are seen) or with the reason
    // it could not be armed.
    virtual Error start(const BackendConfig& cfg, EventSink sink) = 0;

    // Stops delivery and joins the backend thread. Idempotent.
    virtual void stop() = 0;

    // Stable short name: "inotify", "win32", "fsevents" or "kqueue".
    virtual std::string name() const = 0;
};

// Picks the right backend for this OS (see backend_factory.cpp).
std::unique_ptr<Backend> make_backend();

// Individual constructors. Each is defined only on the platform that has it.
std::unique_ptr<Backend> make_inotify_backend();
std::unique_ptr<Backend> make_win32_backend();
std::unique_ptr<Backend> make_fsevents_backend();
std::unique_ptr<Backend> make_kqueue_backend();

}  // namespace tidewatch::platform
