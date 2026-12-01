// mini_test.hpp
// A tiny header-only test helper. It provides TEST(), CHECK() and CHECK_EQ()
// and a run_all() that reports each case. There is no third-party dependency.
#pragma once

#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace mini {

// One registered test case.
struct Case {
    const char* name;
    void (*fn)();
};

// The registry is a function-local static so registration order across
// translation units is safe.
inline std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}

// Number of failed checks in the case that is currently running.
inline int& current_failures() {
    static int failures = 0;
    return failures;
}

// Constructing one of these at namespace scope registers a test.
struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

// Renders a value for a failure message.
template <class T>
std::string show(const T& value) {
    std::ostringstream os;
    os << value;
    return os.str();
}

// Records a failed check and prints where it happened.
inline void report_failure(const char* file, int line, const std::string& what) {
    ++current_failures();
    std::printf("    %s:%d: %s\n", file, line, what.c_str());
}

// Runs every registered case. Returns the process exit code: 0 when all pass.
inline int run_all() {
    int failed_cases = 0;
    for (const Case& c : registry()) {
        current_failures() = 0;
        std::printf("[ RUN  ] %s\n", c.name);
        c.fn();
        if (current_failures() == 0) {
            std::printf("[  OK  ] %s\n", c.name);
        } else {
            std::printf("[ FAIL ] %s (%d failed checks)\n", c.name, current_failures());
            ++failed_cases;
        }
    }
    std::printf("%zu cases, %d failed\n", registry().size(), failed_cases);
    return failed_cases == 0 ? 0 : 1;
}

}  // namespace mini

// Declares and registers a test case.
#define TEST(name)                                         \
    static void name();                                    \
    static ::mini::Registrar mini_registrar_##name(#name, &name); \
    static void name()

// Fails the case (but keeps running it) when `cond` is false.
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) ::mini::report_failure(__FILE__, __LINE__, "CHECK(" #cond ")"); \
    } while (0)

// Fails the case when the two values differ, printing both.
#define CHECK_EQ(a, b)                                                                   \
    do {                                                                                 \
        const auto& mini_a = (a);                                                        \
        const auto& mini_b = (b);                                                        \
        if (!(mini_a == mini_b)) {                                                       \
            ::mini::report_failure(__FILE__, __LINE__,                                   \
                                   std::string("CHECK_EQ(" #a ", " #b "): ") +           \
                                       ::mini::show(mini_a) + " != " + ::mini::show(mini_b)); \
        }                                                                                \
    } while (0)
