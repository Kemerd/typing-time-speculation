// test_debouncer.cpp
// The debouncer is clock-free, so every test drives it with explicit times.
#include <chrono>
#include <string>

#include "mini_test.hpp"
#include "tidewatch/debouncer.hpp"

using tidewatch::DebounceConfig;
using tidewatch::Debouncer;
using tidewatch::Event;
using tidewatch::EventKind;

namespace {

using Clock = Debouncer::Clock;
using ms = std::chrono::milliseconds;

// A fixed origin so "t(60)" always means the same instant.
Clock::time_point t(int millis) { return Clock::time_point{} + std::chrono::seconds(100) + ms(millis); }

// Builds a raw event seen at `millis`.
Event ev(EventKind kind, const std::string& path, int millis, const std::string& old_path = "") {
    Event e;
    e.kind = kind;
    e.path = path;
    e.old_path = old_path;
    e.when = t(millis);
    return e;
}

// quiet 75 ms, cap 200 ms, up to 8 paths: small numbers keep the tests readable.
DebounceConfig small_config() {
    DebounceConfig cfg;
    cfg.quiet_window = ms(75);
    cfg.max_wait = ms(200);
    cfg.max_pending = 8;
    return cfg;
}

}  // namespace

TEST(debouncer_holds_event_until_quiet_window_passes) {
    Debouncer d(small_config());
    d.push(ev(EventKind::modified, "/r/a", 0));
    CHECK(d.poll(t(74)).empty());
    const auto out = d.poll(t(75));
    CHECK_EQ(out.size(), static_cast<std::size_t>(1));
    CHECK(out[0].kind == EventKind::modified);
    CHECK_EQ(d.pending(), static_cast<std::size_t>(0));
}

TEST(debouncer_resets_quiet_window_on_each_event) {
    Debouncer d(small_config());
    d.push(ev(EventKind::modified, "/r/a", 0));
    d.push(ev(EventKind::modified, "/r/a", 60));
    CHECK(d.poll(t(100)).empty());  // only 40 ms since the last write
    CHECK_EQ(d.poll(t(135)).size(), static_cast<std::size_t>(1));
}

TEST(debouncer_merges_repeated_events_into_one) {
    Debouncer d(small_config());
    for (int i = 0; i < 5; ++i) d.push(ev(EventKind::modified, "/r/a", i * 10));
    CHECK_EQ(d.pending(), static_cast<std::size_t>(1));
    CHECK_EQ(d.poll(t(500)).size(), static_cast<std::size_t>(1));
}

TEST(debouncer_created_then_modified_reports_created) {
    Debouncer d(small_config());
    d.push(ev(EventKind::created, "/r/a", 0));
    d.push(ev(EventKind::modified, "/r/a", 5));
    const auto out = d.poll(t(200));
    CHECK_EQ(out.size(), static_cast<std::size_t>(1));
    CHECK(out[0].kind == EventKind::created);
}

TEST(debouncer_drops_paths_created_and_removed_in_one_window) {
    Debouncer d(small_config());
    d.push(ev(EventKind::created, "/r/tmp", 0));
    d.push(ev(EventKind::removed, "/r/tmp", 10));
    CHECK_EQ(d.pending(), static_cast<std::size_t>(0));
    CHECK(d.poll(t(500)).empty());
}

TEST(debouncer_removed_then_created_reports_modified) {
    Debouncer d(small_config());
    d.push(ev(EventKind::removed, "/r/a", 0));
    d.push(ev(EventKind::created, "/r/a", 20));
    const auto out = d.poll(t(300));
    CHECK_EQ(out.size(), static_cast<std::size_t>(1));
    CHECK(out[0].kind == EventKind::modified);
}

TEST(debouncer_keeps_rename_origin) {
    Debouncer d(small_config());
    d.push(ev(EventKind::renamed, "/r/b", 0, "/r/a"));
    const auto out = d.poll(t(100));
    CHECK_EQ(out.size(), static_cast<std::size_t>(1));
    CHECK_EQ(out[0].old_path, std::string("/r/a"));
}

TEST(debouncer_orders_output_by_first_sighting) {
    Debouncer d(small_config());
    d.push(ev(EventKind::modified, "/r/late", 30));
    d.push(ev(EventKind::modified, "/r/early", 10));
    d.push(ev(EventKind::modified, "/r/also_early", 10));
    const auto out = d.poll(t(1000));
    CHECK_EQ(out.size(), static_cast<std::size_t>(3));
    CHECK_EQ(out[0].path, std::string("/r/also_early"));
    CHECK_EQ(out[1].path, std::string("/r/early"));
    CHECK_EQ(out[2].path, std::string("/r/late"));
}

TEST(debouncer_max_wait_releases_a_busy_path) {
    Debouncer d(small_config());
    // A write every 50 ms keeps the quiet window from ever elapsing.
    for (int at = 0; at <= 200; at += 50) d.push(ev(EventKind::modified, "/r/log", at));
    CHECK_EQ(d.poll(t(200)).size(), static_cast<std::size_t>(1));
}

TEST(debouncer_overflow_event_replaces_everything) {
    Debouncer d(small_config());
    d.push(ev(EventKind::modified, "/r/a", 0));
    d.push(ev(EventKind::modified, "/r/b", 0));
    d.push(ev(EventKind::overflow, "", 5));
    CHECK_EQ(d.pending(), static_cast<std::size_t>(1));
    const auto out = d.poll(t(500));
    CHECK_EQ(out.size(), static_cast<std::size_t>(1));
    CHECK(out[0].kind == EventKind::overflow);
}

TEST(debouncer_collapses_to_overflow_past_max_pending) {
    Debouncer d(small_config());
    for (int i = 0; i < 9; ++i) d.push(ev(EventKind::created, "/r/f" + std::to_string(i), i));
    const auto out = d.poll(t(1000));
    CHECK_EQ(out.size(), static_cast<std::size_t>(1));
    CHECK(out[0].kind == EventKind::overflow);
}

TEST(debouncer_flush_returns_everything_pending) {
    Debouncer d(small_config());
    d.push(ev(EventKind::modified, "/r/a", 0));
    d.push(ev(EventKind::created, "/r/b", 1));
    const auto out = d.flush();
    CHECK_EQ(out.size(), static_cast<std::size_t>(2));
    CHECK_EQ(d.pending(), static_cast<std::size_t>(0));
}

TEST(debouncer_next_deadline_tracks_quiet_window) {
    Debouncer d(small_config());
    CHECK(!d.next_deadline().has_value());
    d.push(ev(EventKind::modified, "/r/a", 0));
    d.push(ev(EventKind::modified, "/r/b", 20));
    CHECK(d.next_deadline().value() == t(75));
}

TEST(debouncer_constructor_repairs_nonsense_config) {
    DebounceConfig cfg;
    cfg.quiet_window = ms(-5);
    cfg.max_wait = ms(-5);
    cfg.max_pending = 0;
    Debouncer d(cfg);
    d.push(ev(EventKind::modified, "/r/a", 0));
    CHECK_EQ(d.poll(t(0)).size(), static_cast<std::size_t>(1));
}

// A poll that runs late must still honour max_wait: the path has been pending
// for 230 ms, well over the 200 ms cap, even though its last write was 50 ms ago.
TEST(debouncer_poll_honours_max_wait_when_timer_fires_late) {
    Debouncer d(small_config());
    for (int at = 0; at <= 180; at += 60) d.push(ev(EventKind::modified, "/r/log", at));
    CHECK(d.poll(t(190)).empty());
    const auto out = d.poll(t(230));
    CHECK_EQ(out.size(), static_cast<std::size_t>(1));
    CHECK_EQ(out[0].path, std::string("/r/log"));
}

TEST(debouncer_next_deadline_never_exceeds_max_wait) {
    Debouncer d(small_config());
    for (int at = 0; at <= 180; at += 60) d.push(ev(EventKind::modified, "/r/log", at));
    // quiet window would say 255 ms; the 200 ms cap from the first write wins.
    CHECK(d.next_deadline().value() == t(200));
}
