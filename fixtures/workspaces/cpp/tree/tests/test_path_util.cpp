// test_path_util.cpp
// The pure string helpers in src/path_util.hpp.
#include <string>

#include "mini_test.hpp"
#include "path_util.hpp"

namespace p = tidewatch::path;

TEST(normalize_converts_separators_and_squeezes) {
    CHECK_EQ(p::normalize("a\\b\\\\c"), std::string("a/b/c"));
    CHECK_EQ(p::normalize("/a//b///c/"), std::string("/a/b/c"));
}

TEST(normalize_keeps_roots_intact) {
    CHECK_EQ(p::normalize("/"), std::string("/"));
    CHECK_EQ(p::normalize("C:\\"), std::string("C:/"));
    CHECK_EQ(p::normalize("C:\\work\\"), std::string("C:/work"));
}

TEST(split_segments_skips_empty_pieces) {
    const auto parts = p::split_segments("/a//b/c/");
    CHECK_EQ(parts.size(), static_cast<std::size_t>(3));
    CHECK_EQ(std::string(parts[0]), std::string("a"));
    CHECK_EQ(std::string(parts[2]), std::string("c"));
    CHECK(p::split_segments("").empty());
}

TEST(join_uses_exactly_one_separator) {
    CHECK_EQ(p::join("a", "b"), std::string("a/b"));
    CHECK_EQ(p::join("a/", "b"), std::string("a/b"));
    CHECK_EQ(p::join("a", "/b"), std::string("a/b"));
    CHECK_EQ(p::join("a/", "/b"), std::string("a/b"));
    CHECK_EQ(p::join("", "b"), std::string("b"));
    CHECK_EQ(p::join("a", ""), std::string("a"));
}

TEST(basename_returns_last_segment) {
    CHECK_EQ(std::string(p::basename("/a/b/c.txt")), std::string("c.txt"));
    CHECK(p::basename("/").empty());
}

TEST(relative_to_handles_root_and_children) {
    std::string rel;
    CHECK(p::relative_to("/work/proj", "/work/proj", rel));
    CHECK(rel.empty());
    CHECK(p::relative_to("/work/proj", "/work/proj/src/a.cpp", rel));
    CHECK_EQ(rel, std::string("src/a.cpp"));
    CHECK(p::relative_to("/", "/etc/hosts", rel));
    CHECK_EQ(rel, std::string("etc/hosts"));
}

TEST(relative_to_rejects_siblings_with_shared_prefix) {
    std::string rel;
    CHECK(!p::relative_to("/work/proj", "/work/project/a.cpp", rel));
    CHECK(!p::relative_to("/work/proj", "/work", rel));
    CHECK(!p::relative_to("", "/work", rel));
}

TEST(is_hidden_checks_every_segment) {
    CHECK(p::is_hidden(".git/config"));
    CHECK(p::is_hidden("src/.cache/x"));
    CHECK(!p::is_hidden("src/a.cpp"));
    CHECK(!p::is_hidden("../a.cpp"));
}
