// test_event.cpp
// Formatting and merge rules for tidewatch::Event.
#include <string>

#include "mini_test.hpp"
#include "tidewatch/event.hpp"

using tidewatch::Event;
using tidewatch::EventKind;
using tidewatch::merge_kinds;

namespace {

// Builds an event without a timestamp; the formatters never read it.
Event make(EventKind kind, const std::string& path, const std::string& old_path = "") {
    Event ev;
    ev.kind = kind;
    ev.path = path;
    ev.old_path = old_path;
    return ev;
}

}  // namespace

TEST(event_kind_names_are_stable) {
    CHECK_EQ(std::string(tidewatch::to_string(EventKind::created)), std::string("created"));
    CHECK_EQ(std::string(tidewatch::to_string(EventKind::modified)), std::string("modified"));
    CHECK_EQ(std::string(tidewatch::to_string(EventKind::removed)), std::string("removed"));
    CHECK_EQ(std::string(tidewatch::to_string(EventKind::renamed)), std::string("renamed"));
    CHECK_EQ(std::string(tidewatch::to_string(EventKind::overflow)), std::string("overflow"));
}

TEST(format_event_plain_and_rename) {
    CHECK_EQ(tidewatch::format_event(make(EventKind::modified, "/r/a.cpp")),
             std::string("modified /r/a.cpp"));
    CHECK_EQ(tidewatch::format_event(make(EventKind::renamed, "/r/b.cpp", "/r/a.cpp")),
             std::string("renamed /r/a.cpp -> /r/b.cpp"));
    CHECK_EQ(tidewatch::format_event(make(EventKind::overflow, "")), std::string("overflow"));
}

TEST(event_to_json_escapes_special_characters) {
    const std::string json =
        tidewatch::event_to_json(make(EventKind::created, "/r/we\"ird\\name\n"));
    CHECK_EQ(json, std::string("{\"kind\":\"created\",\"path\":\"/r/we\\\"ird\\\\name\\n\"}"));
}

TEST(event_to_json_includes_old_path_for_renames) {
    const std::string json = tidewatch::event_to_json(make(EventKind::renamed, "/r/b", "/r/a"));
    CHECK_EQ(json, std::string("{\"kind\":\"renamed\",\"path\":\"/r/b\",\"old_path\":\"/r/a\"}"));
}

TEST(merge_created_then_modified_stays_created) {
    EventKind out = EventKind::removed;
    CHECK(merge_kinds(EventKind::created, EventKind::modified, out));
    CHECK(out == EventKind::created);
}

TEST(merge_created_then_removed_cancels) {
    EventKind out = EventKind::modified;
    CHECK(!merge_kinds(EventKind::created, EventKind::removed, out));
}

TEST(merge_removed_then_created_is_modified) {
    EventKind out = EventKind::removed;
    CHECK(merge_kinds(EventKind::removed, EventKind::created, out));
    CHECK(out == EventKind::modified);
}

TEST(merge_modified_then_removed_is_removed) {
    EventKind out = EventKind::modified;
    CHECK(merge_kinds(EventKind::modified, EventKind::removed, out));
    CHECK(out == EventKind::removed);
}

TEST(merge_overflow_always_wins) {
    EventKind out = EventKind::created;
    CHECK(merge_kinds(EventKind::created, EventKind::overflow, out));
    CHECK(out == EventKind::overflow);
    CHECK(merge_kinds(EventKind::overflow, EventKind::removed, out));
    CHECK(out == EventKind::overflow);
}
