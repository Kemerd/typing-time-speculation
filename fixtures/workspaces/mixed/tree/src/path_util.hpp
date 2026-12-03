// path_util.hpp (private)
// Pure string helpers for paths. Nothing here touches the file system, which
// keeps the helpers testable and identical on every platform. All functions
// work on '/'-separated paths; backends convert native separators first.
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace tidewatch::path {

// Converts '\' to '/', collapses runs of '/', and drops a trailing '/' unless
// the whole path is the root ("/" or a drive root such as "C:/").
std::string normalize(std::string_view p);

// Splits on '/' and skips empty pieces. The views point into `p`.
std::vector<std::string_view> split_segments(std::string_view p);

// Joins two paths with exactly one '/' between them. An empty side is ignored.
std::string join(std::string_view a, std::string_view b);

// Last segment of the path, or an empty view for the root.
std::string_view basename(std::string_view p);

// If `path` is `root` or lies below it, stores the part below root in `out`
// (empty for the root itself) and returns true. Both inputs are normalized
// first. A sibling that merely shares a name prefix ("/a/bc" vs "/a/b") is
// not below the root.
bool relative_to(std::string_view root, std::string_view path, std::string& out);

// True when any segment starts with '.', excluding "." and "..".
bool is_hidden(std::string_view relative);

}  // namespace tidewatch::path
