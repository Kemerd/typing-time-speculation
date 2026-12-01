// event.cpp
#include "tidewatch/event.hpp"

#include <cstdio>

namespace tidewatch {

namespace {

// Escapes a string for use inside a JSON string literal.
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                // Remaining control characters become \u00XX escapes.
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

}  // namespace

const char* to_string(EventKind kind) noexcept {
    switch (kind) {
        case EventKind::created: return "created";
        case EventKind::modified: return "modified";
        case EventKind::removed: return "removed";
        case EventKind::renamed: return "renamed";
        case EventKind::overflow: return "overflow";
    }
    return "unknown";
}

std::string format_event(const Event& ev) {
    std::string out = to_string(ev.kind);
    // Overflow has no path; everything else prints the path after the kind.
    if (ev.kind != EventKind::overflow) {
        out += ' ';
        if (ev.kind == EventKind::renamed && !ev.old_path.empty()) {
            out += ev.old_path;
            out += " -> ";
        }
        out += ev.path;
    }
    return out;
}

std::string event_to_json(const Event& ev) {
    std::string out = "{\"kind\":\"";
    out += to_string(ev.kind);
    out += "\",\"path\":\"" + json_escape(ev.path) + "\"";
    if (ev.kind == EventKind::renamed) {
        out += ",\"old_path\":\"" + json_escape(ev.old_path) + "\"";
    }
    out += "}";
    return out;
}

bool merge_kinds(EventKind earlier, EventKind later, EventKind& merged) noexcept {
    // An overflow poisons everything: the caller must rescan anyway.
    if (earlier == EventKind::overflow || later == EventKind::overflow) {
        merged = EventKind::overflow;
        return true;
    }

    switch (earlier) {
        case EventKind::created:
            // Created then removed inside one window never happened.
            if (later == EventKind::removed) return false;
            merged = EventKind::created;
            return true;
        case EventKind::modified:
            if (later == EventKind::removed) merged = EventKind::removed;
            else if (later == EventKind::renamed) merged = EventKind::renamed;
            else merged = EventKind::modified;
            return true;
        case EventKind::removed:
            // A removal followed by a re-creation is, to the caller, a rewrite.
            merged = (later == EventKind::created) ? EventKind::modified : EventKind::removed;
            return true;
        case EventKind::renamed:
            if (later == EventKind::removed) merged = EventKind::removed;
            else if (later == EventKind::created) merged = EventKind::created;
            else merged = EventKind::renamed;
            return true;
        case EventKind::overflow:
            break;  // handled above
    }
    merged = later;
    return true;
}

}  // namespace tidewatch
