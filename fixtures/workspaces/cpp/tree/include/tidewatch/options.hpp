// tidewatch/options.hpp
// Tunables for one watch. Every default lives here so docs and tests can point
// at a single place.
#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

namespace tidewatch {

// How long a path must stay silent before its event is delivered.
inline constexpr std::chrono::milliseconds kDefaultQuietMs{75};

// Upper bound on how long a constantly changing path may be held back.
inline constexpr std::chrono::milliseconds kDefaultMaxWaitMs{1000};

// Number of distinct pending paths before the debouncer gives up and reports
// a single overflow event instead.
inline constexpr std::size_t kDefaultMaxPending = 4096;

// Settings for Watcher::start.
struct WatchOptions {
    // Watch the whole subtree rather than only the root directory.
    bool recursive{true};

    // Follow symbolic links to directories while walking the tree.
    bool follow_symlinks{false};

    // Quiet period required before a path's event is delivered.
    std::chrono::milliseconds quiet_window{kDefaultQuietMs};

    // A path that keeps changing is still delivered after this long.
    std::chrono::milliseconds max_wait{kDefaultMaxWaitMs};

    // Pending-path cap, see kDefaultMaxPending.
    std::size_t max_pending{kDefaultMaxPending};

    // Glob patterns relative to the root. Empty `include` accepts everything.
    std::vector<std::string> include;
    std::vector<std::string> exclude;
};

}  // namespace tidewatch
