#pragma once

// The version of YatricesEngine, taken from project(... VERSION x.y.z) in the top
// CMakeLists.txt, so there is only one place to change it. The fallback numbers below are
// used only when the headers are compiled without CMake.

#include <string>

#ifndef YATRICES_VERSION_MAJOR
#define YATRICES_VERSION_MAJOR 0
#endif
#ifndef YATRICES_VERSION_MINOR
#define YATRICES_VERSION_MINOR 0
#endif
#ifndef YATRICES_VERSION_PATCH
#define YATRICES_VERSION_PATCH 8
#endif

// One number that grows with every release: 0.0.8 gives 8, 1.2.3 gives 10203.
#define YATRICES_VERSION \
    (YATRICES_VERSION_MAJOR * 10000 + YATRICES_VERSION_MINOR * 100 + YATRICES_VERSION_PATCH)

namespace yatrices {

inline constexpr int version_major = YATRICES_VERSION_MAJOR;
inline constexpr int version_minor = YATRICES_VERSION_MINOR;
inline constexpr int version_patch = YATRICES_VERSION_PATCH;

// "0.0.8"
[[nodiscard]] inline std::string version() {
    return std::to_string(version_major) + "." + std::to_string(version_minor) + "." +
           std::to_string(version_patch);
}

}
