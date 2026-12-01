// watcher.cpp
// Glue between the OS backend, the path filter and the debouncer.
//
//   backend thread --> EventQueue --> watcher thread --> filter --> Debouncer --> callback
#include "tidewatch/watcher.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <thread>
#include <utility>

#include "path_util.hpp"
#include "platform/backend.hpp"
#include "platform/event_queue.hpp"
#include "tidewatch/debouncer.hpp"
#include "tidewatch/glob.hpp"

namespace fs = std::filesystem;

namespace tidewatch {

namespace {

// Raw events buffered between the backend and the watcher thread.
constexpr std::size_t kQueueCapacity = 16384;

// How long the watcher thread sleeps when nothing is pending.
constexpr std::chrono::milliseconds kIdleWait{250};

// Copies the debounce-related options into the debouncer's own config struct.
// This is the one place WatchOptions::quiet_window is read for debouncing.
DebounceConfig make_debounce_config(const WatchOptions& opts) {
    DebounceConfig cfg;
    cfg.quiet_window = opts.quiet_window;
    cfg.max_wait = opts.max_wait;
    cfg.max_pending = opts.max_pending;
    return cfg;
}

// Checks the options for values that would make the watcher misbehave.
Error validate_options(const WatchOptions& opts) {
    if (opts.quiet_window.count() < 0) {
        return Error(Errc::invalid_argument, "quiet_window must not be negative");
    }
    if (opts.max_wait < opts.quiet_window) {
        return Error(Errc::invalid_argument, "max_wait must be at least quiet_window");
    }
    if (opts.max_pending == 0) {
        return Error(Errc::invalid_argument, "max_pending must be at least 1");
    }
    return {};
}

}  // namespace

// All state of a running watch. Kept behind a pointer so the public header
// does not expose threads, mutexes or platform types.
struct Watcher::Impl {
    std::mutex lifecycle_mu;  // serializes start() and stop()
    std::atomic<bool> running{false};

    std::string root;
    EventCallback callback;
    PathFilter filter;
    std::unique_ptr<Debouncer> debouncer;
    std::unique_ptr<platform::Backend> backend;
    std::unique_ptr<platform::EventQueue> queue;
    std::thread thread;
    std::string backend_name;

    // True when an event should reach the debouncer: it lies under the root
    // (but is not the root) and passes the include/exclude filter.
    bool accept(const Event& ev) const {
        if (ev.kind == EventKind::overflow) return true;
        std::string rel;
        if (!path::relative_to(root, ev.path, rel) || rel.empty()) return false;
        return filter.accepts(rel);
    }

    // Hands a batch to the user callback, shielding the thread from exceptions.
    void deliver(const std::vector<Event>& batch) const {
        if (batch.empty() || !callback) return;
        try {
            callback(batch);
        } catch (...) {
            // A throwing callback must not kill the watcher thread.
        }
    }

    // Thread body: move events from the queue through the filter and debouncer.
    void pump() {
        std::vector<Event> raw;
        for (;;) {
            // Sleep until the next debounce deadline, but never longer than kIdleWait.
            auto wait = kIdleWait;
            if (auto due = debouncer->next_deadline()) {
                const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                    *due - Debouncer::Clock::now());
                wait = std::clamp(left, std::chrono::milliseconds{1}, kIdleWait);
            }

            raw.clear();
            const bool alive = queue->wait_pop_all(raw, wait);
            for (Event& ev : raw) {
                if (accept(ev)) debouncer->push(std::move(ev));
            }
            deliver(debouncer->poll(Debouncer::Clock::now()));
            if (!alive) break;
        }
        // The queue is closed: report whatever is still pending.
        deliver(debouncer->flush());
    }
};

Watcher::Watcher() : impl_(std::make_unique<Impl>()) {}

Watcher::~Watcher() { stop(); }

Error Watcher::start(std::string_view root, const WatchOptions& opts, EventCallback callback) {
    Impl& s = *impl_;
    std::lock_guard<std::mutex> lock(s.lifecycle_mu);

    // Reject bad input before touching any OS resource.
    if (s.running.load()) return Error(Errc::already_running, "watcher is already running");
    if (!callback) return Error(Errc::invalid_argument, "callback must not be empty");
    if (root.empty()) return Error(Errc::invalid_argument, "root must not be empty");
    if (Error e = validate_options(opts)) return e;

    // Resolve the root to an absolute path and make sure it is a directory.
    std::error_code ec;
    const fs::path abs = fs::absolute(fs::path(std::string(root)), ec);
    if (ec) return Error(Errc::invalid_argument, "cannot resolve root: " + ec.message());
    if (!fs::exists(abs, ec)) return Error(Errc::not_found, "no such directory: " + std::string(root));
    if (!fs::is_directory(abs, ec)) {
        return Error(Errc::not_a_directory, "not a directory: " + std::string(root));
    }

    // Compile the glob filters; a bad pattern fails the whole start.
    Error filter_err;
    PathFilter filter = PathFilter::from_options(opts, &filter_err);
    if (filter_err) return filter_err;

    s.root = path::normalize(abs.generic_string());
    s.callback = std::move(callback);
    s.filter = std::move(filter);
    s.debouncer = std::make_unique<Debouncer>(make_debounce_config(opts));
    s.queue = std::make_unique<platform::EventQueue>(kQueueCapacity);
    s.backend = platform::make_backend();

    // The sink runs on the backend thread: stamp missing times and enqueue.
    platform::EventQueue* queue = s.queue.get();
    platform::BackendConfig cfg;
    cfg.root = s.root;
    cfg.recursive = opts.recursive;
    cfg.follow_symlinks = opts.follow_symlinks;
    Error err = s.backend->start(cfg, [queue](Event&& ev) {
        if (ev.when == Event{}.when) ev.when = std::chrono::steady_clock::now();
        queue->push(std::move(ev));
    });
    if (err) {
        s.backend.reset();
        s.queue.reset();
        s.debouncer.reset();
        return err;
    }

    s.backend_name = s.backend->name();
    s.running.store(true);
    s.thread = std::thread([&s] { s.pump(); });
    return {};
}

void Watcher::stop() {
    Impl& s = *impl_;
    std::lock_guard<std::mutex> lock(s.lifecycle_mu);
    if (!s.running.exchange(false)) return;

    // Stop the producer first so nothing is pushed into a closing queue.
    s.backend->stop();
    s.queue->close();
    if (s.thread.joinable()) s.thread.join();

    s.backend.reset();
    s.queue.reset();
    s.debouncer.reset();
    s.backend_name.clear();
}

bool Watcher::running() const noexcept { return impl_->running.load(); }

std::string Watcher::backend_name() const {
    std::lock_guard<std::mutex> lock(impl_->lifecycle_mu);
    return impl_->backend_name;
}

}  // namespace tidewatch
