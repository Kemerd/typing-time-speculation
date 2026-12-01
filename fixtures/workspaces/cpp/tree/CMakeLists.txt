# Top-level build for tidewatch, a debounced directory watcher.
cmake_minimum_required(VERSION 3.21)

# The project version is mirrored by include/tidewatch/version.hpp; keep both in sync.
project(tidewatch
    VERSION 0.4.0
    DESCRIPTION "Watch directories and deliver debounced file-change events"
    LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(TIDEWATCH_BUILD_TESTS "Build the unit tests" ON)
option(TIDEWATCH_BUILD_TOOLS "Build the tidewatch command line tool" ON)
option(TIDEWATCH_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(TIDEWATCH_BUILD_SHARED "Build libtidewatch as a shared library" OFF)

# ---------------------------------------------------------------------------
# Language level and output layout
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Keep every binary in one place so the tests and the CLI are easy to find.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Interface target that carries the warning flags for our own code only.
add_library(tidewatch_warnings INTERFACE)
if(MSVC)
    target_compile_options(tidewatch_warnings INTERFACE /W4 /permissive- /utf-8)
    if(TIDEWATCH_WARNINGS_AS_ERRORS)
        target_compile_options(tidewatch_warnings INTERFACE /WX)
    endif()
else()
    target_compile_options(tidewatch_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow)
    if(TIDEWATCH_WARNINGS_AS_ERRORS)
        target_compile_options(tidewatch_warnings INTERFACE -Werror)
    endif()
endif()

# ---------------------------------------------------------------------------
# Subdirectories
# ---------------------------------------------------------------------------
add_subdirectory(src)

if(TIDEWATCH_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

if(TIDEWATCH_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Install rules: headers plus the library target.
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
install(DIRECTORY include/tidewatch DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS tidewatch
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
