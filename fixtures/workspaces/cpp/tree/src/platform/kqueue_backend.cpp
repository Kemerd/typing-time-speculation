// platform/kqueue_backend.cpp
// macOS fallback backend built on kqueue. kqueue needs an open descriptor per
// watched vnode, so the backend watches directories (to see entries come and
// go) plus as many files as the descriptor budget allows. After every wakeup it
// rescans the tree and diffs against its last snapshot, which also covers
// files it holds no descriptor for.
#if defined(__APPLE__)

#include <fcntl.h>
#include <sys/event.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <map>
#include <thread>
#include <unordered_map>

#include "path_util.hpp"
#include "platform/backend.hpp"

namespace fs = std::filesystem;

namespace tidewatch::platform {

namespace {

// Cap on descriptors this backend opens; the process limit is usually 256.
constexpr std::size_t kMaxOpenFds = 192;

// How long kevent() sleeps before the thread rechecks the stop flag.
constexpr long kWakeIntervalMs = 200;

// What the last scan saw for one path; enough to detect a modification.
struct Stamp {
    std::int64_t mtime_ns{0};
    std::uintmax_t size{0};
    bool is_dir{false};
};

class KqueueBackend final : public Backend {
public:
    ~KqueueBackend() override { stop(); }

    Error start(const BackendConfig& cfg, EventSink sink) override {
        if (running_.load()) return Error(Errc::already_running, "kqueue backend already started");
        if (!sink) return Error(Errc::invalid_argument, "kqueue backend needs an event sink");

        cfg_ = cfg;
        sink_ = std::move(sink);

        kq_ = ::kqueue();
        if (kq_ < 0) return Error(Errc::backend_failure, "kqueue() failed");

        // Take the first snapshot and open the watched vnodes before returning.
        snapshot_ = scan();
        rearm();

        running_.store(true);
        thread_ = std::thread([this] { run(); });
        return {};
    }

    void stop() override {
        if (!running_.exchange(false)) return;
        if (thread_.joinable()) thread_.join();
        close_vnodes();
        if (kq_ >= 0) ::close(kq_);
        kq_ = -1;
    }

    std::string name() const override { return "kqueue"; }

private:
    // Walks the tree and records a Stamp per path.
    std::map<std::string, Stamp> scan() const {
        std::map<std::string, Stamp> out;
        std::error_code ec;
        auto opts = cfg_.follow_symlinks ? fs::directory_options::follow_directory_symlink
                                         : fs::directory_options::none;

        // Non-recursive watches only look at the root's direct children.
        auto visit = [&](const fs::directory_entry& e) {
            std::error_code e1, e2, e3;
            Stamp s;
            s.is_dir = e.is_directory(e1);
            s.size = s.is_dir ? 0 : e.file_size(e2);
            const auto t = e.last_write_time(e3);
            s.mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             t.time_since_epoch()).count();
            out[path::normalize(e.path().generic_string())] = s;
        };
        if (cfg_.recursive) {
            for (fs::recursive_directory_iterator it(cfg_.root, opts, ec), end; !ec && it != end;
                 it.increment(ec)) {
                visit(*it);
            }
        } else {
            for (fs::directory_iterator it(cfg_.root, opts, ec), end; !ec && it != end;
                 it.increment(ec)) {
                visit(*it);
            }
        }
        return out;
    }

    // Opens a descriptor for the root, every directory, then files while the
    // budget lasts, and registers them with the kqueue.
    void rearm() {
        close_vnodes();
        std::vector<std::string> targets;
        targets.push_back(cfg_.root);
        for (const auto& kv : snapshot_) {
            if (kv.second.is_dir) targets.push_back(kv.first);
        }
        for (const auto& kv : snapshot_) {
            if (!kv.second.is_dir) targets.push_back(kv.first);
        }

        for (const std::string& p : targets) {
            if (fds_.size() >= kMaxOpenFds) break;
            const int fd = ::open(p.c_str(), O_EVTONLY);
            if (fd < 0) continue;
            struct kevent change;
            EV_SET(&change, fd, EVFILT_VNODE, EV_ADD | EV_CLEAR,
                   NOTE_WRITE | NOTE_DELETE | NOTE_RENAME | NOTE_EXTEND | NOTE_ATTRIB, 0, nullptr);
            if (::kevent(kq_, &change, 1, nullptr, 0, nullptr) < 0) {
                ::close(fd);
                continue;
            }
            fds_.push_back(fd);
        }
    }

    void close_vnodes() {
        for (int fd : fds_) ::close(fd);
        fds_.clear();
    }

    void run() {
        struct kevent out[16];
        while (running_.load()) {
            timespec timeout{0, kWakeIntervalMs * 1000000L};
            const int n = ::kevent(kq_, nullptr, 0, out, 16, &timeout);
            if (n <= 0) continue;  // timeout or EINTR: just recheck the flag

            // Something changed: diff a fresh scan against the old snapshot.
            diff_and_emit();
            rearm();
        }
    }

    // Compares a new scan with the previous one and emits one event per difference.
    void diff_and_emit() {
        const auto now = std::chrono::steady_clock::now();
        auto fresh = scan();

        for (const auto& kv : fresh) {
            auto old = snapshot_.find(kv.first);
            Event ev;
            ev.path = kv.first;
            ev.when = now;
            if (old == snapshot_.end()) {
                ev.kind = EventKind::created;
            } else if (!kv.second.is_dir && (old->second.mtime_ns != kv.second.mtime_ns ||
                                             old->second.size != kv.second.size)) {
                ev.kind = EventKind::modified;
            } else {
                continue;
            }
            sink_(std::move(ev));
        }
        for (const auto& kv : snapshot_) {
            if (fresh.count(kv.first)) continue;
            Event ev;
            ev.kind = EventKind::removed;
            ev.path = kv.first;
            ev.when = now;
            sink_(std::move(ev));
        }
        snapshot_ = std::move(fresh);
    }

    BackendConfig cfg_;
    EventSink sink_;
    int kq_{-1};
    std::vector<int> fds_;
    std::map<std::string, Stamp> snapshot_;
    std::atomic<bool> running_{false};
    std::thread thread_;
};

}  // namespace

std::unique_ptr<Backend> make_kqueue_backend() { return std::make_unique<KqueueBackend>(); }

}  // namespace tidewatch::platform

#endif  // __APPLE__
