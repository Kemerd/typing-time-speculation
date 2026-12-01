// tidewatch/event.hpp
// The change event delivered to callers, plus the rules for merging several
// raw events on one path into a single event.
#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace tidewatch {

// What happened to a path. `overflow` means the OS queue dropped events and the
// caller should rescan the tree.
enum class EventKind : std::uint8_t { created, modified, removed, renamed, overflow };

// One file-system change. Paths are absolute and use '/' as the separator on
// every platform.
struct Event {
    EventKind kind{EventKind::modified};
    std::string path;      // the affected path (the new path for renames)
    std::string old_path;  // only set for EventKind::renamed
    std::chrono::steady_clock::time_point when{};  // when the backend saw it
};

// Lowercase name of a kind: "created", "modified", "removed", "renamed", "overflow".
const char* to_string(EventKind kind) noexcept;

// One-line text form, for example "modified /src/a.cpp".
std::string format_event(const Event& ev);

// One-line JSON object with kind, path and (for renames) old_path.
std::string event_to_json(const Event& ev);

// Folds `later` into `earlier` for the same path, the way the debouncer does.
// Returns false when the pair cancels out (a file created then removed inside
// one window never existed as far as the caller is concerned); otherwise
// stores the combined kind in `merged` and returns true.
bool merge_kinds(EventKind earlier, EventKind later, EventKind& merged) noexcept;

}  // namespace tidewatch
