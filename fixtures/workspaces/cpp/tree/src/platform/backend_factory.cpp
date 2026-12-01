// platform/backend_factory.cpp
// Chooses the backend for the operating system this library was built for.
#include <memory>
#include <utility>

#include "platform/backend.hpp"

namespace tidewatch::platform {

#if defined(__APPLE__)

namespace {

// FSEvents is the best macOS backend, but stream creation can fail (sandboxed
// processes, network volumes, exhausted streams). FallbackBackend tries the
// primary first and quietly switches to the secondary (kqueue) when the
// primary refuses to start.
class FallbackBackend final : public Backend {
public:
    FallbackBackend(std::unique_ptr<Backend> primary, std::unique_ptr<Backend> secondary)
        : primary_(std::move(primary)), secondary_(std::move(secondary)) {}

    Error start(const BackendConfig& cfg, EventSink sink) override {
        // Try FSEvents first; keep a copy of the sink for the fallback attempt.
        Error err = primary_->start(cfg, sink);
        if (!err) {
            active_ = primary_.get();
            return {};
        }

        // The primary failed, so make sure it holds nothing, then try kqueue.
        primary_->stop();
        err = secondary_->start(cfg, std::move(sink));
        if (!err) active_ = secondary_.get();
        return err;
    }

    void stop() override {
        if (active_) active_->stop();
        active_ = nullptr;
    }

    std::string name() const override { return active_ ? active_->name() : primary_->name(); }

private:
    std::unique_ptr<Backend> primary_;
    std::unique_ptr<Backend> secondary_;
    Backend* active_{nullptr};  // whichever backend actually started
};

}  // namespace

std::unique_ptr<Backend> make_backend() {
    return std::make_unique<FallbackBackend>(make_fsevents_backend(), make_kqueue_backend());
}

#elif defined(_WIN32)

std::unique_ptr<Backend> make_backend() { return make_win32_backend(); }

#elif defined(__linux__)

std::unique_ptr<Backend> make_backend() { return make_inotify_backend(); }

#else
#error "tidewatch: unsupported platform"
#endif

}  // namespace tidewatch::platform
