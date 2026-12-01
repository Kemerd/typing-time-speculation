// glob.cpp
#include "tidewatch/glob.hpp"

#include <cstddef>
#include <utility>

#include "path_util.hpp"

namespace tidewatch {

namespace {

// Matches one character class starting at pattern[pi] == '['. On success
// stores the index just past the closing ']' in `next` and whether `ch` is in
// the class in `hit`. Returns false for an unterminated class.
bool match_class(std::string_view pat, std::size_t pi, char ch, std::size_t& next, bool& hit) {
    std::size_t i = pi + 1;
    bool negate = false;
    if (i < pat.size() && (pat[i] == '!' || pat[i] == '^')) {
        negate = true;
        ++i;
    }

    bool found = false;
    bool first = true;
    // A ']' directly after the opening bracket is a literal member.
    while (i < pat.size() && (pat[i] != ']' || first)) {
        first = false;
        char lo = pat[i];
        char hi = lo;
        // "a-z" style range, but a trailing '-' is a literal dash.
        if (i + 2 < pat.size() && pat[i + 1] == '-' && pat[i + 2] != ']') {
            hi = pat[i + 2];
            i += 2;
        }
        if (ch >= lo && ch <= hi) found = true;
        ++i;
    }
    if (i >= pat.size()) return false;  // no closing bracket

    next = i + 1;
    hit = (found != negate);
    return true;
}

// Matches a single path segment against a single pattern segment with the
// classic iterative wildcard algorithm (remember the last '*' and retry).
bool match_segment(std::string_view pat, std::string_view str) {
    std::size_t pi = 0, si = 0;
    std::size_t star_pi = std::string_view::npos, star_si = 0;

    while (si < str.size()) {
        bool advanced = false;
        if (pi < pat.size()) {
            const char pc = pat[pi];
            if (pc == '*') {
                // Remember where the star was; first try matching it to nothing.
                star_pi = pi++;
                star_si = si;
                continue;
            }
            if (pc == '?') {
                ++pi;
                ++si;
                advanced = true;
            } else if (pc == '[') {
                std::size_t next = 0;
                bool hit = false;
                if (match_class(pat, pi, str[si], next, hit) && hit) {
                    pi = next;
                    ++si;
                    advanced = true;
                }
            } else if (pc == str[si]) {
                ++pi;
                ++si;
                advanced = true;
            }
        }
        if (advanced) continue;

        // Mismatch: let the last star swallow one more character and retry.
        if (star_pi == std::string_view::npos) return false;
        pi = star_pi + 1;
        si = ++star_si;
    }

    // Only trailing stars may remain in the pattern.
    while (pi < pat.size() && pat[pi] == '*') ++pi;
    return pi == pat.size();
}

// Cheap syntax check used by compile(): every '[' needs a matching ']'.
bool brackets_balanced(std::string_view seg) {
    for (std::size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] != '[') continue;
        std::size_t next = 0;
        bool hit = false;
        if (!match_class(seg, i, 'a', next, hit)) return false;
        i = next - 1;
    }
    return true;
}

}  // namespace

Glob Glob::compile(std::string_view pattern, Error* err) {
    Glob g;
    if (pattern.empty()) {
        if (err) *err = Error(Errc::invalid_argument, "empty glob pattern");
        return g;
    }

    // Split the normalized pattern and classify every segment.
    const std::string norm = path::normalize(pattern);
    for (std::string_view seg : path::split_segments(norm)) {
        Segment s;
        if (seg == "**") {
            s.double_star = true;
        } else {
            if (!brackets_balanced(seg)) {
                if (err) {
                    *err = Error(Errc::invalid_argument,
                                 "unterminated '[' in glob: " + std::string(pattern));
                }
                return Glob{};
            }
            s.text = std::string(seg);
        }
        g.segments_.push_back(std::move(s));
    }

    g.pattern_ = norm;
    return g;
}

bool Glob::match_from(const std::vector<Segment>& pat, std::size_t pi,
                      const std::vector<std::string_view>& parts, std::size_t si) {
    // Pattern exhausted: the match is complete only if the path is too.
    if (pi == pat.size()) return si == parts.size();

    if (pat[pi].double_star) {
        // "**" swallows one or more path segments; try every length.
        for (std::size_t k = si + 1; k <= parts.size(); ++k) {
            if (match_from(pat, pi + 1, parts, k)) return true;
        }
        return false;
    }

    // An ordinary segment needs a path segment to match against.
    if (si >= parts.size()) return false;
    if (!match_segment(pat[pi].text, parts[si])) return false;
    return match_from(pat, pi + 1, parts, si + 1);
}

bool Glob::matches(std::string_view path_in) const {
    if (segments_.empty()) return false;
    const std::string norm = path::normalize(path_in);
    const auto parts = path::split_segments(norm);
    return match_from(segments_, 0, parts, 0);
}

PathFilter PathFilter::from_options(const WatchOptions& opts, Error* err) {
    PathFilter f;
    for (const auto& p : opts.include) {
        Error e = f.add_include(p);
        if (e) {
            if (err) *err = e;
            return PathFilter{};
        }
    }
    for (const auto& p : opts.exclude) {
        Error e = f.add_exclude(p);
        if (e) {
            if (err) *err = e;
            return PathFilter{};
        }
    }
    return f;
}

Error PathFilter::add_include(std::string_view pattern) {
    Error err;
    Glob g = Glob::compile(pattern, &err);
    if (err) return err;
    include_.push_back(std::move(g));
    return {};
}

Error PathFilter::add_exclude(std::string_view pattern) {
    Error err;
    Glob g = Glob::compile(pattern, &err);
    if (err) return err;
    exclude_.push_back(std::move(g));
    return {};
}

bool PathFilter::accepts(std::string_view relative_path) const {
    // Excludes always win over includes.
    for (const Glob& g : exclude_) {
        if (g.matches(relative_path)) return false;
    }
    if (include_.empty()) return true;
    for (const Glob& g : include_) {
        if (g.matches(relative_path)) return true;
    }
    return false;
}

}  // namespace tidewatch
