# Backend selection. Exactly one primary backend is compiled per OS; macOS also
# compiles the kqueue backend because FSEvents can fail to start (see
# backend_factory.cpp).

set(TIDEWATCH_PLATFORM_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/backend_factory.cpp)

if(WIN32)
    list(APPEND TIDEWATCH_PLATFORM_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/win32_backend.cpp)
elseif(APPLE)
    list(APPEND TIDEWATCH_PLATFORM_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/fsevents_backend.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kqueue_backend.cpp)
    # FSEvents lives in CoreServices; the stream callbacks need CoreFoundation.
    find_library(TIDEWATCH_CORE_SERVICES CoreServices REQUIRED)
    find_library(TIDEWATCH_CORE_FOUNDATION CoreFoundation REQUIRED)
    target_link_libraries(tidewatch PRIVATE
        ${TIDEWATCH_CORE_SERVICES} ${TIDEWATCH_CORE_FOUNDATION})
elseif(UNIX)
    list(APPEND TIDEWATCH_PLATFORM_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/inotify_backend.cpp)
else()
    message(FATAL_ERROR "tidewatch has no backend for this platform")
endif()

# The sources belong to the parent target, so attach them from here.
target_sources(tidewatch PRIVATE ${TIDEWATCH_PLATFORM_SOURCES})
