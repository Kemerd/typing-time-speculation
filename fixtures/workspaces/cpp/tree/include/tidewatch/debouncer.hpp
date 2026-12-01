// tidewatch/debouncer.hpp
// Coalesces bursts of raw events into one event per path.
//
// The debouncer owns no thread and reads no clock: callers push events, then
// call poll() with the current time. That keeps it deterministic in tests.
#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "tidewatch/event.hpp"
#include "tidewatch/options.hpp"

namespace tidewatch {

// The three numbers the debouncer needs; Watcher derives them from WatchOptions.
struct DebounceConfig {
    std::chrono::milliseconds quiet_window{kDefaultQuietMs};
    std::chrono::milliseconds max_wait{kDefaultMaxWaitMs};
    std::size_t max_pending{kDefaultMaxPending};
};

class Debouncer {
public:
    using Clock = std::chrono::steady_clock;

    explicit Debouncer(DebounceConfig cfg = {});

    // Records one raw event. Events for a path already pending are merged with
    // merge_kinds(); a pair that cancels out removes the pending entry.
    void push(Event ev);

    // Removes and returns every entry that is ready at `now`: quiet for at
    // least quiet_window, or pending for at least max_wait. Ordered by first
    // sighting, then path.
    std::vector<Event> poll(Clock::time_point now);

    // Removes and returns everything, ready or not. Used when a watch stops.
    std::vector<Event> flush();

    // Earliest time at which poll() could return something, if anything is pending.
    std::optional<Clock::time_point> next_deadline() const;

    std::size_t pending() const noexcept { return entries_.size(); }

private:
    struct Entry {
        Event ev;
        Clock::time_point first_seen;  // when the entry was created
        Clock::time_point last_seen;   // when the latest raw event arrived
    };

    // True when `entry` may be delivered at `now`.
    bool ready(const Entry& entry, Clock::time_point now) const;

    // Replaces all pending state with one overflow event.
    void collapse_to_overflow(Clock::time_point when);

    DebounceConfig cfg_;
    std::unordered_map<std::string, Entry> entries_;
};

}  // namespace tidewatch
