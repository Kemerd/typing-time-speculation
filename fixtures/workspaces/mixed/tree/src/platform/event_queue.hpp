// platform/event_queue.hpp (private)
// A bounded, blocking hand-off between the backend thread (producer) and the
// watcher thread (consumer).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

#include "tidewatch/event.hpp"

namespace tidewatch::platform {

class EventQueue {
public:
    // `capacity` is the number of events held before new ones are dropped.
    explicit EventQueue(std::size_t capacity) : capacity_(capacity == 0 ? 1 : capacity) {}

    // Producer side. When the queue is full the event is dropped and a single
    // overflow marker is queued so the consumer knows it missed something.
    void push(Event&& ev) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (closed_) return;
            if (items_.size() >= capacity_) {
                dropped_ = true;
            } else {
                items_.push_back(std::move(ev));
            }
        }
        cv_.notify_one();
    }

    // Consumer side. Waits up to `timeout` for events and moves everything that
    // is queued into `out`. Returns false only when the queue is closed and
    // fully drained; a plain timeout returns true with `out` empty.
    bool wait_pop_all(std::vector<Event>& out, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait_for(lock, timeout, [this] { return closed_ || dropped_ || !items_.empty(); });

        // Hand over the queued events in arrival order.
        for (auto& ev : items_) out.push_back(std::move(ev));
        items_.clear();

        // Append the overflow marker after the survivors it follows.
        if (dropped_) {
            Event marker;
            marker.kind = EventKind::overflow;
            marker.when = std::chrono::steady_clock::now();
            out.push_back(std::move(marker));
            dropped_ = false;
        }
        return !(closed_ && out.empty());
    }

    // Wakes the consumer and makes later pushes no-ops.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Event> items_;
    std::size_t capacity_;
    bool dropped_{false};
    bool closed_{false};
};

}  // namespace tidewatch::platform
