# The tidewatch library: portable core plus one backend per operating system.

set(TIDEWATCH_CORE_SOURCES
    event.cpp
    glob.cpp
    path_util.cpp
    debouncer.cpp
    watcher.cpp)

if(TIDEWATCH_BUILD_SHARED)
    add_library(tidewatch SHARED ${TIDEWATCH_CORE_SOURCES})
else()
    add_library(tidewatch STATIC ${TIDEWATCH_CORE_SOURCES})
endif()
add_library(tidewatch::tidewatch ALIAS tidewatch)

# Public headers live in include/, private ones (path_util.hpp, platform/) beside the sources.
target_include_directories(tidewatch
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})

target_compile_features(tidewatch PUBLIC cxx_std_20)
target_link_libraries(tidewatch PRIVATE tidewatch_warnings)

# Threads are needed by the watcher loop on every platform.
find_package(Threads REQUIRED)
target_link_libraries(tidewatch PUBLIC Threads::Threads)

# Pull in the backend sources and system libraries for this OS.
add_subdirectory(platform)
