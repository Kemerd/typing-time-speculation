// tidewatch/glob.hpp
// Path-filter module: shell-style glob patterns and an include/exclude filter.
//
// Pattern syntax (segments are separated by '/'):
//   *      any run of characters inside one segment
//   ?      exactly one character inside one segment
//   [abc]  one character from the set; ranges (a-z) and negation ([!abc]) work
//   **     a whole segment that matches zero or more directories
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "tidewatch/error.hpp"
#include "tidewatch/options.hpp"

namespace tidewatch {

// A compiled glob pattern. Cheap to copy, immutable after compile().
class Glob {
public:
    // Compiles `pattern`. On a malformed pattern returns an empty Glob (which
    // matches nothing) and fills `err` when it is not null.
    static Glob compile(std::string_view pattern, Error* err = nullptr);

    // True when the '/'-separated relative `path` matches the whole pattern.
    bool matches(std::string_view path) const;

    const std::string& pattern() const noexcept { return pattern_; }
    bool empty() const noexcept { return segments_.empty(); }

private:
    // One '/'-delimited piece of the pattern.
    struct Segment {
        bool double_star{false};  // the segment is exactly "**"
        std::string text;         // otherwise the segment pattern
    };

    std::string pattern_;
    std::vector<Segment> segments_;

    // Recursive matcher: pattern segments from `pi` against path parts from `si`.
    static bool match_from(const std::vector<Segment>& pat, std::size_t pi,
                           const std::vector<std::string_view>& parts, std::size_t si);
};

// Decides whether a relative path is interesting. A path is accepted when it
// matches at least one include pattern (or there are none) and no exclude.
class PathFilter {
public:
    PathFilter() = default;

    // Builds a filter from the include/exclude lists of `opts`.
    static PathFilter from_options(const WatchOptions& opts, Error* err = nullptr);

    Error add_include(std::string_view pattern);
    Error add_exclude(std::string_view pattern);

    // `relative_path` uses '/' separators and has no leading slash.
    bool accepts(std::string_view relative_path) const;

private:
    std::vector<Glob> include_;
    std::vector<Glob> exclude_;
};

}  // namespace tidewatch
