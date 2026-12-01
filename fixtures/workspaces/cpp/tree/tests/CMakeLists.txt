# Unit tests. They run on mini_test.hpp, so no third-party framework is fetched.

add_executable(tidewatch_tests
    test_main.cpp
    test_event.cpp
    test_glob.cpp
    test_path_util.cpp
    test_debouncer.cpp)

# path_util.hpp is a private header of the library; the tests exercise it directly.
target_include_directories(tidewatch_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tidewatch_tests PRIVATE tidewatch::tidewatch tidewatch_warnings)

# ctest runs the binary once; each case reports its own pass or fail line.
add_test(NAME tidewatch_unit COMMAND tidewatch_tests)

# The data directory holds sample material that the docs and bug reports refer to.
set_tests_properties(tidewatch_unit PROPERTIES
    ENVIRONMENT "TIDEWATCH_TEST_DATA=${CMAKE_CURRENT_SOURCE_DIR}/data"
    TIMEOUT 60)
