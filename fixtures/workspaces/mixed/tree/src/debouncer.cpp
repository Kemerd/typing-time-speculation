// debouncer.cpp
#include "tidewatch/debouncer.hpp"

#include <algorithm>
#include <utility>

namespace tidewatch {

namespace {

// Key under which the single overflow entry is stored. It cannot collide with
// a real path because backends only emit absolute paths.
const char* const kOverflowKey = "<overflow>";

}  // namespace

Debouncer::Debouncer(DebounceConfig cfg) : cfg_(cfg) {
    // Guard against nonsense so poll() can never spin or divide by zero later.
    if (cfg_.quiet_window.count() < 0) cfg_.quiet_window = std::chrono::milliseconds{0};
    if (cfg_.max_wait < cfg_.quiet_window) cfg_.max_wait = cfg_.quiet_window;
    if (cfg_.max_pending == 0) cfg_.max_pending = 1;
}

void Debouncer::push(Event ev) {
    // An overflow event replaces whatever was pending: the caller rescans anyway.
    if (ev.kind == EventKind::overflow) {
        collapse_to_overflow(ev.when);
        return;
    }

    auto it = entries_.find(ev.path);
    if (it == entries_.end()) {
        // Too many distinct paths: stop tracking them one by one.
        if (entries_.size() >= cfg_.max_pending) {
            collapse_to_overflow(ev.when);
            return;
        }
        const auto when = ev.when;
        std::string key = ev.path;
        entries_.emplace(std::move(key), Entry{std::move(ev), when, when});
        return;
    }

    // The path is already pending: fold the new event into the old one.
    Entry& entry = it->second;
    EventKind merged = entry.ev.kind;
    if (!merge_kinds(entry.ev.kind, ev.kind, merged)) {
        entries_.erase(it);  // created then removed: nothing to report
        return;
    }

    // A rename keeps the origin of the first rename in the chain.
    if (merged == EventKind::renamed && entry.ev.kind != EventKind::renamed) {
        entry.ev.old_path = ev.old_path;
    }
    entry.ev.kind = merged;
    entry.last_seen = ev.when;
}

bool Debouncer::ready(const Entry& entry, Clock::time_point now) const {
    // Quiet long enough since the latest raw event.
    if (now - entry.last_seen >= cfg_.quiet_window) return true;
    // Or held back long enough that waiting longer would starve the caller. This
    // is measured against `now`, not the last raw event, so a poll that runs
    // late still flushes a path whose stream has just gone quiet for a moment.
    return now - entry.first_seen >= cfg_.max_wait;
}

std::vector<Event> Debouncer::poll(Clock::time_point now) {
    struct Ready {
        Clock::time_point first_seen;
        Event ev;
    };
    std::vector<Ready> out;

    // Collect ready entries first; erasing while iterating would invalidate us.
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (ready(it->second, now)) {
            out.push_back({it->second.first_seen, std::move(it->second.ev)});
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }

    // Deterministic order: oldest first, ties broken by path.
    std::sort(out.begin(), out.end(), [](const Ready& a, const Ready& b) {
        if (a.first_seen != b.first_seen) return a.first_seen < b.first_seen;
        return a.ev.path < b.ev.path;
    });

    std::vector<Event> events;
    events.reserve(out.size());
    for (auto& r : out) events.push_back(std::move(r.ev));
    return events;
}

std::vector<Event> Debouncer::flush() {
    // A far-future "now" makes every entry ready, and poll() already sorts.
    return poll(Clock::time_point::max());
}

std::optional<Debouncer::Clock::time_point> Debouncer::next_deadline() const {
    if (entries_.empty()) return std::nullopt;

    // The earliest expiry among all pending entries: either the quiet window
    // after the latest event or the max_wait cap after the first one.
    std::optional<Clock::time_point> best;
    for (const auto& kv : entries_) {
        const Entry& e = kv.second;
        const Clock::time_point due =
            std::min(e.last_seen + cfg_.quiet_window, e.first_seen + cfg_.max_wait);
        if (!best || due < *best) best = due;
    }
    return best;
}

void Debouncer::collapse_to_overflow(Clock::time_point when) {
    entries_.clear();
    Event ev;
    ev.kind = EventKind::overflow;
    ev.when = when;
    entries_.emplace(kOverflowKey, Entry{std::move(ev), when, when});
}

}  // namespace tidewatch
