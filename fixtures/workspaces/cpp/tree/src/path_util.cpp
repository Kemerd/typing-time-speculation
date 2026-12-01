// path_util.cpp
#include "path_util.hpp"

#include <cstddef>

namespace tidewatch::path {

namespace {

// True for "C:" style drive prefixes so "C:/" is treated as a root.
bool has_drive_prefix(std::string_view p) {
    return p.size() >= 2 && p[1] == ':' &&
           ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z'));
}

}  // namespace

std::string normalize(std::string_view p) {
    std::string out;
    out.reserve(p.size());

    // Copy while mapping separators and squeezing repeats.
    for (char c : p) {
        if (c == '\\') c = '/';
        if (c == '/' && !out.empty() && out.back() == '/') continue;
        out.push_back(c);
    }

    // Strip one trailing '/' unless the path is a root.
    if (out.size() > 1 && out.back() == '/') {
        const bool drive_root = out.size() == 3 && has_drive_prefix(out);
        if (!drive_root) out.pop_back();
    }
    return out;
}

std::vector<std::string_view> split_segments(std::string_view p) {
    std::vector<std::string_view> parts;
    std::size_t start = 0;

    // Walk the string once, emitting each non-empty run between separators.
    for (std::size_t i = 0; i <= p.size(); ++i) {
        if (i == p.size() || p[i] == '/') {
            if (i > start) parts.push_back(p.substr(start, i - start));
            start = i + 1;
        }
    }
    return parts;
}

std::string join(std::string_view a, std::string_view b) {
    if (a.empty()) return std::string(b);
    if (b.empty()) return std::string(a);

    std::string out(a);
    // Avoid doubling the separator when either side already carries one.
    const bool a_slash = out.back() == '/';
    const bool b_slash = b.front() == '/';
    if (a_slash && b_slash) {
        out.append(b.substr(1));
    } else if (!a_slash && !b_slash) {
        out.push_back('/');
        out.append(b);
    } else {
        out.append(b);
    }
    return out;
}

std::string_view basename(std::string_view p) {
    const auto parts = split_segments(p);
    if (parts.empty()) return {};
    return parts.back();
}

bool relative_to(std::string_view root, std::string_view path, std::string& out) {
    const std::string r = normalize(root);
    const std::string p = normalize(path);
    out.clear();

    // The root itself maps to the empty relative path.
    if (p == r) return true;
    if (r.empty() || p.size() <= r.size()) return false;
    if (p.compare(0, r.size(), r) != 0) return false;

    // The character after the prefix must be a separator, unless the root
    // already ends with one ("/" or "C:/").
    std::size_t cut = r.size();
    if (r.back() != '/') {
        if (p[cut] != '/') return false;
        ++cut;
    }
    out = p.substr(cut);
    return true;
}

bool is_hidden(std::string_view relative) {
    for (std::string_view seg : split_segments(relative)) {
        if (seg.size() > 1 && seg.front() == '.' && seg != "..") return true;
    }
    return false;
}

}  // namespace tidewatch::path
