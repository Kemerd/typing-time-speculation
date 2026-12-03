// test_glob.cpp
// Glob matching and the include/exclude PathFilter.
#include <string>

#include "mini_test.hpp"
#include "tidewatch/glob.hpp"

using tidewatch::Error;
using tidewatch::Glob;
using tidewatch::PathFilter;

namespace {

// Compiles a pattern and fails the test case if the pattern is rejected.
Glob must_compile(const char* pattern) {
    Error err;
    Glob g = Glob::compile(pattern, &err);
    CHECK(!err);
    return g;
}

}  // namespace

TEST(glob_star_matches_within_one_segment) {
    const Glob g = must_compile("*.cpp");
    CHECK(g.matches("main.cpp"));
    CHECK(g.matches(".cpp"));
    CHECK(!g.matches("main.hpp"));
    CHECK(!g.matches("src/main.cpp"));  // '*' never crosses a '/'
}

TEST(glob_question_mark_matches_one_character) {
    const Glob g = must_compile("file?.txt");
    CHECK(g.matches("file1.txt"));
    CHECK(!g.matches("file.txt"));
    CHECK(!g.matches("file12.txt"));
}

TEST(glob_character_class_and_ranges) {
    const Glob g = must_compile("log[0-9].txt");
    CHECK(g.matches("log7.txt"));
    CHECK(!g.matches("logx.txt"));
    const Glob vowels = must_compile("[aeiou]*");
    CHECK(vowels.matches("apple"));
    CHECK(!vowels.matches("pear"));
}

TEST(glob_negated_class) {
    const Glob g = must_compile("[!_]*.hpp");
    CHECK(g.matches("event.hpp"));
    CHECK(!g.matches("_internal.hpp"));
}

TEST(glob_literal_segments_must_match_exactly) {
    const Glob g = must_compile("src/platform/*.cpp");
    CHECK(g.matches("src/platform/inotify_backend.cpp"));
    CHECK(!g.matches("src/inotify_backend.cpp"));
    CHECK(!g.matches("src/platform/sub/x.cpp"));
}

TEST(glob_double_star_matches_many_directories) {
    const Glob g = must_compile("src/**/*.cpp");
    CHECK(g.matches("src/platform/inotify_backend.cpp"));
    CHECK(g.matches("src/a/b/c/d.cpp"));
    CHECK(!g.matches("tests/a.cpp"));
}

TEST(glob_leading_double_star) {
    const Glob g = must_compile("**/CMakeLists.txt");
    CHECK(g.matches("src/platform/CMakeLists.txt"));
    CHECK(g.matches("tools/CMakeLists.txt"));
    CHECK(!g.matches("tools/CMakeLists.cmake"));
}

TEST(glob_trailing_double_star_matches_everything_below) {
    const Glob g = must_compile("build/**");
    CHECK(g.matches("build/a"));
    CHECK(g.matches("build/a/b/c"));
    CHECK(!g.matches("buildx/a"));
}

// A "**" segment stands for zero or more directories, so "src/**/x.cpp" has
// to match a file that sits directly in src.
TEST(glob_double_star_matches_zero_directories) {
    const Glob g = must_compile("src/**/x.cpp");
    CHECK(g.matches("src/x.cpp"));
    CHECK(g.matches("src/a/x.cpp"));
    const Glob lead = must_compile("**/x.cpp");
    CHECK(lead.matches("x.cpp"));
}

TEST(glob_backslashes_are_treated_as_separators) {
    const Glob g = must_compile("src/*.cpp");
    CHECK(g.matches("src\\a.cpp"));
}

TEST(glob_rejects_unterminated_class) {
    Error err;
    const Glob g = Glob::compile("log[0-9.txt", &err);
    CHECK(static_cast<bool>(err));
    CHECK(g.empty());
    CHECK(!g.matches("log5.txt"));
}

TEST(glob_rejects_empty_pattern) {
    Error err;
    Glob::compile("", &err);
    CHECK(static_cast<bool>(err));
}

TEST(filter_without_includes_accepts_everything_not_excluded) {
    PathFilter f;
    CHECK(!f.add_exclude("*.tmp"));
    CHECK(f.accepts("a.cpp"));
    CHECK(!f.accepts("scratch.tmp"));
}

TEST(filter_include_restricts_the_set) {
    PathFilter f;
    CHECK(!f.add_include("**/*.cpp"));
    CHECK(!f.add_include("**/*.hpp"));
    CHECK(f.accepts("src/a.cpp"));
    CHECK(f.accepts("include/a.hpp"));
    CHECK(!f.accepts("README.md"));
}

TEST(filter_exclude_wins_over_include) {
    PathFilter f;
    CHECK(!f.add_include("src/**"));
    CHECK(!f.add_exclude("src/generated/**"));
    CHECK(f.accepts("src/a.cpp"));
    CHECK(!f.accepts("src/generated/b.cpp"));
}

TEST(filter_from_options_reports_bad_patterns) {
    tidewatch::WatchOptions opts;
    opts.include = {"*.cpp", "bad[pattern"};
    Error err;
    PathFilter f = PathFilter::from_options(opts, &err);
    CHECK(static_cast<bool>(err));
    CHECK(f.accepts("anything"));  // a failed build yields the empty filter
}
