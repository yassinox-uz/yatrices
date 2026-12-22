cmake_minimum_required(VERSION 3.20)
project(Yatrices VERSION 0.0.8 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(YATRICES_BUILD_TESTS    "Build the C++ tests"                                ON)
option(YATRICES_BUILD_EXAMPLES "Build the C++ examples"                             ON)
option(YATRICES_BUILD_PYTHON   "Build the yatricespy module with pybind11"          ON)
option(YATRICES_BUILD_CAPI     "Build the plain C interface (for C, ctypes, ...)"  OFF) # Here is the C API
option(YATRICES_DEBUG          "Check every index in v[i], A(i, j) and the row helpers" OFF)

set(YATRICES_SPEED "" CACHE STRING
    "Speed method: SCALAR, UNROLL, ACCUMULATORS, OMP_SIMD or THREADS (empty: the one chosen in cpp/src/internal.hpp)")
set(YATRICES_SPEED_METHODS SCALAR UNROLL ACCUMULATORS OMP_SIMD THREADS)
set_property(CACHE YATRICES_SPEED PROPERTY STRINGS "" ${YATRICES_SPEED_METHODS})
string(TOUPPER "${YATRICES_SPEED}" YATRICES_SPEED)
if(YATRICES_SPEED AND NOT YATRICES_SPEED IN_LIST YATRICES_SPEED_METHODS)
    list(JOIN YATRICES_SPEED_METHODS ", " _yatrices_methods)
    message(FATAL_ERROR
        "YATRICES_SPEED='${YATRICES_SPEED}' is not a speed method. "
        "Choose one of: ${_yatrices_methods}.")
endif()
if(YATRICES_SPEED)
    message(STATUS "Yatrices speed method: ${YATRICES_SPEED}")
else()
    message(STATUS "Yatrices speed method: the one selected in cpp/src/internal.hpp")
endif()

if(YATRICES_BUILD_TESTS)
    enable_testing()
endif()

add_subdirectory(cpp)

if(YATRICES_BUILD_PYTHON OR YATRICES_BUILD_CAPI)
    add_subdirectory(python)
endif()
