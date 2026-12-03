// platform/win32_backend.cpp
// Windows backend built on ReadDirectoryChangesW with overlapped I/O. One
// directory handle covers the whole subtree when `recursive` is set, so no
// per-directory bookkeeping is needed.
#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <atomic>
#include <thread>
#include <vector>

#include "path_util.hpp"
#include "platform/backend.hpp"

namespace tidewatch::platform {

namespace {

// Size of the buffer the kernel fills with FILE_NOTIFY_INFORMATION records. It
// must be DWORD aligned and stay below 64 KiB for network shares.
constexpr DWORD kBufferBytes = 64 * 1024;

// Which kinds of change we ask the kernel to report.
constexpr DWORD kNotifyFilter = FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_DIR_NAME |
                                FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_SIZE |
                                FILE_NOTIFY_CHANGE_CREATION;

// Converts a UTF-16 buffer (not null terminated) to UTF-8, '/'-separated.
std::string wide_to_utf8(const wchar_t* data, int count) {
    if (!data || count <= 0) return {};
    const int need = ::WideCharToMultiByte(CP_UTF8, 0, data, count, nullptr, 0, nullptr, nullptr);
    if (need <= 0) return {};
    std::string out(static_cast<std::size_t>(need), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, data, count, out.data(), need, nullptr, nullptr);
    return path::normalize(out);
}

// Converts UTF-8 to UTF-16 for the Win32 API.
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int need = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()),
                                           nullptr, 0);
    if (need <= 0) return {};
    std::wstring out(static_cast<std::size_t>(need), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), need);
    return out;
}

class Win32Backend final : public Backend {
public:
    ~Win32Backend() override { stop(); }

    Error start(const BackendConfig& cfg, EventSink sink) override {
        if (running_.load()) return Error(Errc::already_running, "win32 backend already started");
        if (!sink) return Error(Errc::invalid_argument, "win32 backend needs an event sink");

        cfg_ = cfg;
        sink_ = std::move(sink);

        // FILE_FLAG_BACKUP_SEMANTICS is required to open a directory; OVERLAPPED
        // lets the thread wait on either a change or the stop event.
        dir_ = ::CreateFileW(utf8_to_wide(cfg_.root).c_str(), FILE_LIST_DIRECTORY,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                             OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED,
                             nullptr);
        if (dir_ == INVALID_HANDLE_VALUE) {
            return Error(Errc::backend_failure,
                         "CreateFileW failed for " + cfg_.root + " (error " +
                             std::to_string(::GetLastError()) + ")");
        }

        // Manual-reset events: one for I/O completion, one to request shutdown.
        io_event_ = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        stop_event_ = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!io_event_ || !stop_event_) {
            close_handles();
            return Error(Errc::backend_failure, "CreateEventW failed");
        }

        // Issue the first read here so the watch is armed when start() returns.
        if (!arm_read()) {
            close_handles();
            return Error(Errc::backend_failure, "ReadDirectoryChangesW failed");
        }

        running_.store(true);
        thread_ = std::thread([this] { run(); });
        return {};
    }

    void stop() override {
        if (!running_.exchange(false)) return;
        ::SetEvent(stop_event_);
        // Cancel the outstanding read so the thread can leave GetOverlappedResult.
        ::CancelIoEx(dir_, &overlapped_);
        if (thread_.joinable()) thread_.join();
        close_handles();
    }

    std::string name() const override { return "win32"; }

private:
    // Queues one asynchronous directory read into buffer_.
    bool arm_read() {
        buffer_.assign(kBufferBytes, 0);
        ::ZeroMemory(&overlapped_, sizeof(overlapped_));
        overlapped_.hEvent = io_event_;
        ::ResetEvent(io_event_);
        DWORD ignored = 0;
        return ::ReadDirectoryChangesW(dir_, buffer_.data(), kBufferBytes,
                                       cfg_.recursive ? TRUE : FALSE, kNotifyFilter, &ignored,
                                       &overlapped_, nullptr) != 0;
    }

    void run() {
        HANDLE waits[2] = {io_event_, stop_event_};
        while (running_.load()) {
            const DWORD which = ::WaitForMultipleObjects(2, waits, FALSE, INFINITE);
            if (which != WAIT_OBJECT_0) break;  // stop requested or wait failure

            DWORD bytes = 0;
            const BOOL ok = ::GetOverlappedResult(dir_, &overlapped_, &bytes, FALSE);
            if (!ok) break;

            if (bytes == 0) {
                // A zero-length completion means the kernel buffer overflowed.
                Event ev;
                ev.kind = EventKind::overflow;
                ev.when = std::chrono::steady_clock::now();
                sink_(std::move(ev));
            } else {
                handle_buffer(bytes);
            }
            if (!arm_read()) break;
        }
    }

    // Walks the chain of FILE_NOTIFY_INFORMATION records in buffer_.
    void handle_buffer(DWORD bytes) {
        const auto now = std::chrono::steady_clock::now();
        std::string old_name;  // pending FILE_ACTION_RENAMED_OLD_NAME
        std::size_t offset = 0;

        while (offset + sizeof(FILE_NOTIFY_INFORMATION) <= bytes) {
            const auto* info =
                reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(buffer_.data() + offset);
            const std::string rel =
                wide_to_utf8(info->FileName, static_cast<int>(info->FileNameLength / sizeof(WCHAR)));
            const std::string full = path::join(cfg_.root, rel);

            Event ev;
            ev.path = full;
            ev.when = now;
            bool emit = true;

            switch (info->Action) {
                case FILE_ACTION_ADDED: ev.kind = EventKind::created; break;
                case FILE_ACTION_REMOVED: ev.kind = EventKind::removed; break;
                case FILE_ACTION_MODIFIED: ev.kind = EventKind::modified; break;
                case FILE_ACTION_RENAMED_OLD_NAME:
                    // Wait for the NEW_NAME record that always follows.
                    old_name = full;
                    emit = false;
                    break;
                case FILE_ACTION_RENAMED_NEW_NAME:
                    ev.kind = EventKind::renamed;
                    ev.old_path = old_name;
                    // An unpaired new name means the source was outside the tree.
                    if (old_name.empty()) ev.kind = EventKind::created;
                    old_name.clear();
                    break;
                default: emit = false; break;
            }
            if (emit) sink_(std::move(ev));

            if (info->NextEntryOffset == 0) break;
            offset += info->NextEntryOffset;
        }

        // A dangling OLD_NAME at the end of the buffer means the target left the tree.
        if (!old_name.empty()) {
            Event gone;
            gone.kind = EventKind::removed;
            gone.path = old_name;
            gone.when = now;
            sink_(std::move(gone));
        }
    }

    void close_handles() {
        if (io_event_) ::CloseHandle(io_event_);
        if (stop_event_) ::CloseHandle(stop_event_);
        if (dir_ != INVALID_HANDLE_VALUE) ::CloseHandle(dir_);
        io_event_ = stop_event_ = nullptr;
        dir_ = INVALID_HANDLE_VALUE;
    }

    BackendConfig cfg_;
    EventSink sink_;
    HANDLE dir_{INVALID_HANDLE_VALUE};
    HANDLE io_event_{nullptr};
    HANDLE stop_event_{nullptr};
    OVERLAPPED overlapped_{};
    std::vector<char> buffer_;
    std::atomic<bool> running_{false};
    std::thread thread_;
};

}  // namespace

std::unique_ptr<Backend> make_win32_backend() { return std::make_unique<Win32Backend>(); }

}  // namespace tidewatch::platform

#endif  // _WIN32
