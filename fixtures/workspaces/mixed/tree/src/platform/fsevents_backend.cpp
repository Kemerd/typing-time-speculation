// platform/fsevents_backend.cpp
// macOS backend built on the FSEvents API. FSEvents reports on a whole subtree
// from one stream and survives sleep and wake, so it is preferred over kqueue.
// A stream that cannot be created makes start() fail; backend_factory.cpp then
// falls back to the kqueue backend.
#if defined(__APPLE__)

#include <CoreServices/CoreServices.h>
#include <dispatch/dispatch.h>
#include <unistd.h>

#include <atomic>
#include <string>

#include "path_util.hpp"
#include "platform/backend.hpp"

namespace tidewatch::platform {

namespace {

// Seconds FSEvents may coalesce notifications before invoking the callback.
constexpr CFTimeInterval kLatencySeconds = 0.05;

class FSEventsBackend final : public Backend {
public:
    ~FSEventsBackend() override { stop(); }

    Error start(const BackendConfig& cfg, EventSink sink) override {
        if (stream_) return Error(Errc::already_running, "fsevents backend already started");
        if (!sink) return Error(Errc::invalid_argument, "fsevents backend needs an event sink");

        cfg_ = cfg;
        sink_ = std::move(sink);

        // Build the one-element path array FSEvents wants.
        CFStringRef cf_root = CFStringCreateWithCString(kCFAllocatorDefault, cfg_.root.c_str(),
                                                        kCFStringEncodingUTF8);
        if (!cf_root) return Error(Errc::invalid_argument, "root path is not valid UTF-8");
        CFArrayRef paths = CFArrayCreate(kCFAllocatorDefault, reinterpret_cast<const void**>(&cf_root),
                                         1, &kCFTypeArrayCallBacks);
        CFRelease(cf_root);
        if (!paths) return Error(Errc::backend_failure, "CFArrayCreate failed");

        // Per-file events and no deferral: we want every change, immediately.
        FSEventStreamContext ctx{0, this, nullptr, nullptr, nullptr};
        const FSEventStreamCreateFlags flags =
            kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagNoDefer;
        stream_ = FSEventStreamCreate(kCFAllocatorDefault, &FSEventsBackend::on_events, &ctx,
                                      paths, kFSEventStreamEventIdSinceNow, kLatencySeconds, flags);
        CFRelease(paths);
        if (!stream_) return Error(Errc::backend_failure, "FSEventStreamCreate failed");

        // Callbacks run on a private serial queue instead of a run loop thread.
        queue_ = dispatch_queue_create("tidewatch.fsevents", DISPATCH_QUEUE_SERIAL);
        FSEventStreamSetDispatchQueue(stream_, queue_);
        if (!FSEventStreamStart(stream_)) {
            release_stream();
            return Error(Errc::backend_failure, "FSEventStreamStart failed");
        }
        return {};
    }

    void stop() override {
        if (!stream_) return;
        FSEventStreamStop(stream_);
        // Drain the queue so no callback runs after this point.
        dispatch_sync(queue_, ^{});
        release_stream();
    }

    std::string name() const override { return "fsevents"; }

private:
    // C callback registered with the stream; forwards to the instance.
    static void on_events(ConstFSEventStreamRef, void* info, size_t count, void* paths,
                          const FSEventStreamEventFlags flags[], const FSEventStreamEventId[]) {
        auto* self = static_cast<FSEventsBackend*>(info);
        if (!self) return;
        self->handle(count, static_cast<char**>(paths), flags);
    }

    void handle(size_t count, char** paths, const FSEventStreamEventFlags* flags) {
        const auto now = std::chrono::steady_clock::now();
        for (size_t i = 0; i < count; ++i) {
            const FSEventStreamEventFlags f = flags[i];

            // The kernel or user-space queue dropped events: ask for a rescan.
            if (f & (kFSEventStreamEventFlagMustScanSubDirs | kFSEventStreamEventFlagUserDropped |
                     kFSEventStreamEventFlagKernelDropped)) {
                Event ov;
                ov.kind = EventKind::overflow;
                ov.when = now;
                sink_(std::move(ov));
                continue;
            }

            Event ev;
            ev.path = path::normalize(paths[i]);
            ev.when = now;

            // One item can carry several flags (created and modified, for
            // example); we report the most meaningful one.
            if (f & kFSEventStreamEventFlagItemRemoved) {
                ev.kind = EventKind::removed;
            } else if (f & kFSEventStreamEventFlagItemRenamed) {
                // FSEvents does not pair the two halves, so treat a rename as
                // created when the path exists and removed when it does not.
                ev.kind = path_exists(ev.path) ? EventKind::created : EventKind::removed;
            } else if (f & kFSEventStreamEventFlagItemCreated) {
                ev.kind = EventKind::created;
            } else if (f & (kFSEventStreamEventFlagItemModified |
                            kFSEventStreamEventFlagItemInodeMetaMod)) {
                ev.kind = EventKind::modified;
            } else {
                continue;  // flags we do not report (xattr changes, finder info)
            }
            sink_(std::move(ev));
        }
    }

    static bool path_exists(const std::string& p) {
        return ::access(p.c_str(), F_OK) == 0;
    }

    void release_stream() {
        if (stream_) {
            FSEventStreamInvalidate(stream_);
            FSEventStreamRelease(stream_);
            stream_ = nullptr;
        }
        if (queue_) {
            dispatch_release(queue_);
            queue_ = nullptr;
        }
    }

    BackendConfig cfg_;
    EventSink sink_;
    FSEventStreamRef stream_{nullptr};
    dispatch_queue_t queue_{nullptr};
};

}  // namespace

std::unique_ptr<Backend> make_fsevents_backend() { return std::make_unique<FSEventsBackend>(); }

}  // namespace tidewatch::platform

#endif  // __APPLE__
