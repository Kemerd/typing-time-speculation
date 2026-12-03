// platform/inotify_backend.cpp
// Linux backend built on inotify. inotify watches single directories, so for a
// recursive watch we keep one watch descriptor per directory and add watches
// for directories that appear later.
#if defined(__linux__)

#include <errno.h>
#include <poll.h>
#include <sys/inotify.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <thread>
#include <unordered_map>

#include "path_util.hpp"
#include "platform/backend.hpp"

namespace fs = std::filesystem;

namespace tidewatch::platform {

namespace {

// Size of the buffer handed to read(2) on the inotify descriptor. It must hold
// at least one event plus the longest file name (sizeof(inotify_event) + NAME_MAX + 1).
constexpr std::size_t kReadBufferBytes = 4096;

// The events we subscribe to for every directory.
constexpr std::uint32_t kWatchMask = IN_CREATE | IN_DELETE | IN_MODIFY | IN_CLOSE_WRITE |
                                     IN_MOVED_FROM | IN_MOVED_TO | IN_DELETE_SELF |
                                     IN_MOVE_SELF | IN_ONLYDIR | IN_EXCL_UNLINK;

class InotifyBackend final : public Backend {
public:
    ~InotifyBackend() override { stop(); }

    Error start(const BackendConfig& cfg, EventSink sink) override {
        if (running_.load()) return Error(Errc::already_running, "inotify backend already started");
        if (!sink) return Error(Errc::invalid_argument, "inotify backend needs an event sink");

        cfg_ = cfg;
        sink_ = std::move(sink);

        // IN_NONBLOCK lets the thread poll() with a timeout and still read safely.
        fd_ = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
        if (fd_ < 0) {
            return Error(Errc::backend_failure,
                         std::string("inotify_init1 failed: ") + std::strerror(errno));
        }

        // Arm the root (and its subtree) before the thread starts, so changes
        // made right after start() returns are not missed.
        Error err = add_tree(cfg_.root);
        if (err) {
            close_all();
            return err;
        }

        // A pipe wakes the poll() loop immediately when stop() is called.
        if (::pipe(wake_) != 0) {
            close_all();
            return Error(Errc::backend_failure,
                         std::string("pipe failed: ") + std::strerror(errno));
        }

        running_.store(true);
        thread_ = std::thread([this] { run(); });
        return {};
    }

    void stop() override {
        if (!running_.exchange(false)) return;
        // Wake the thread, wait for it, then release the descriptors.
        const char byte = 'x';
        if (wake_[1] >= 0) (void)!::write(wake_[1], &byte, 1);
        if (thread_.joinable()) thread_.join();
        close_all();
    }

    std::string name() const override { return "inotify"; }

private:
    // Registers a watch on one directory. Returns limit_reached when the
    // per-user inotify watch limit is exhausted (ENOSPC).
    Error add_watch(const std::string& dir) {
        const int wd = ::inotify_add_watch(fd_, dir.c_str(), kWatchMask);
        if (wd < 0) {
            if (errno == ENOSPC) {
                return Error(Errc::limit_reached,
                             "inotify watch limit reached; raise fs.inotify.max_user_watches");
            }
            return Error(Errc::backend_failure,
                         "inotify_add_watch(" + dir + ") failed: " + std::strerror(errno));
        }
        wd_to_path_[wd] = dir;
        return {};
    }

    // Adds `dir` and, for recursive watches, every directory below it.
    Error add_tree(const std::string& dir) {
        Error err = add_watch(dir);
        if (err || !cfg_.recursive) return err;

        std::error_code ec;
        auto opts = cfg_.follow_symlinks ? fs::directory_options::follow_directory_symlink
                                         : fs::directory_options::none;
        fs::recursive_directory_iterator it(dir, opts, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            // Skip anything that is not a directory; files are covered by their parent.
            std::error_code type_ec;
            if (!it->is_directory(type_ec) || type_ec) continue;
            err = add_watch(path::normalize(it->path().generic_string()));
            if (err) return err;
        }
        return {};
    }

    // Thread body: poll, read a batch, translate it.
    void run() {
        std::vector<char> buf(kReadBufferBytes);
        pollfd fds[2];
        fds[0] = {fd_, POLLIN, 0};
        fds[1] = {wake_[0], POLLIN, 0};

        while (running_.load()) {
            const int rc = ::poll(fds, 2, -1);
            if (rc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (fds[1].revents & POLLIN) break;  // stop() wrote to the pipe
            if (!(fds[0].revents & POLLIN)) continue;

            // Drain the descriptor; EAGAIN means we have read everything for now.
            for (;;) {
                const ssize_t n = ::read(fd_, buf.data(), buf.size());
                if (n < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (n == 0) break;
                handle_buffer(buf.data(), static_cast<std::size_t>(n));
            }
        }
    }

    // Walks the packed inotify_event records in one read() result.
    void handle_buffer(const char* data, std::size_t size) {
        std::size_t off = 0;
        while (off + sizeof(inotify_event) <= size) {
            const auto* ev = reinterpret_cast<const inotify_event*>(data + off);
            off += sizeof(inotify_event) + ev->len;
            translate(*ev);
        }
    }

    // Converts one kernel event into zero or one tidewatch events.
    void translate(const inotify_event& ev) {
        const auto now = std::chrono::steady_clock::now();

        // The kernel dropped events: tell the caller to rescan.
        if (ev.mask & IN_Q_OVERFLOW) {
            Event out;
            out.kind = EventKind::overflow;
            out.when = now;
            sink_(std::move(out));
            return;
        }

        // A watch that went away (IN_IGNORED) is forgotten silently.
        if (ev.mask & IN_IGNORED) {
            wd_to_path_.erase(ev.wd);
            return;
        }

        auto it = wd_to_path_.find(ev.wd);
        if (it == wd_to_path_.end()) return;
        const std::string full = ev.len > 0 ? path::join(it->second, ev.name) : it->second;

        Event out;
        out.path = full;
        out.when = now;

        if (ev.mask & IN_MOVED_FROM) {
            // Hold the source until the matching IN_MOVED_TO shows up.
            pending_from_[ev.cookie] = full;
            out.kind = EventKind::removed;
            // A rename inside the tree is reported as one event once the target
            // arrives; if it never does the source is reported as removed.
            moved_out_.push_back({ev.cookie, full, now});
            flush_stale_moves(now, sink_);
            return;
        }
        if (ev.mask & IN_MOVED_TO) {
            auto from = pending_from_.find(ev.cookie);
            if (from != pending_from_.end()) {
                out.kind = EventKind::renamed;
                out.old_path = from->second;
                drop_pending(ev.cookie);
            } else {
                out.kind = EventKind::created;  // moved in from outside the tree
            }
            if ((ev.mask & IN_ISDIR) && cfg_.recursive) (void)add_tree(full);
            sink_(std::move(out));
            return;
        }
        if (ev.mask & IN_CREATE) {
            out.kind = EventKind::created;
            // New directories need their own watch (and may already hold files).
            if ((ev.mask & IN_ISDIR) && cfg_.recursive) (void)add_tree(full);
            sink_(std::move(out));
            return;
        }
        if (ev.mask & (IN_DELETE | IN_DELETE_SELF)) {
            out.kind = EventKind::removed;
            sink_(std::move(out));
            return;
        }
        if (ev.mask & (IN_MODIFY | IN_CLOSE_WRITE)) {
            out.kind = EventKind::modified;
            sink_(std::move(out));
        }
    }

    // A moved-from record waiting for its partner.
    struct MovedOut {
        std::uint32_t cookie;
        std::string path;
        std::chrono::steady_clock::time_point seen;
    };

    // Forgets a paired move.
    void drop_pending(std::uint32_t cookie) {
        pending_from_.erase(cookie);
        for (auto it = moved_out_.begin(); it != moved_out_.end(); ++it) {
            if (it->cookie == cookie) {
                moved_out_.erase(it);
                return;
            }
        }
    }

    // Sources whose partner never arrived within 50 ms left the tree: report removal.
    static constexpr std::chrono::milliseconds kMovePairWindow{50};
    void flush_stale_moves(std::chrono::steady_clock::time_point now, const EventSink& sink) {
        for (auto it = moved_out_.begin(); it != moved_out_.end();) {
            if (now - it->seen < kMovePairWindow) {
                ++it;
                continue;
            }
            Event gone;
            gone.kind = EventKind::removed;
            gone.path = it->path;
            gone.when = it->seen;
            pending_from_.erase(it->cookie);
            it = moved_out_.erase(it);
            sink(std::move(gone));
        }
    }

    void close_all() {
        if (fd_ >= 0) ::close(fd_);
        if (wake_[0] >= 0) ::close(wake_[0]);
        if (wake_[1] >= 0) ::close(wake_[1]);
        fd_ = wake_[0] = wake_[1] = -1;
        wd_to_path_.clear();
        pending_from_.clear();
        moved_out_.clear();
    }

    BackendConfig cfg_;
    EventSink sink_;
    int fd_{-1};
    int wake_[2]{-1, -1};
    std::atomic<bool> running_{false};
    std::thread thread_;
    std::unordered_map<int, std::string> wd_to_path_;
    std::unordered_map<std::uint32_t, std::string> pending_from_;
    std::vector<MovedOut> moved_out_;
};

}  // namespace

std::unique_ptr<Backend> make_inotify_backend() { return std::make_unique<InotifyBackend>(); }

}  // namespace tidewatch::platform

#endif  // __linux__
