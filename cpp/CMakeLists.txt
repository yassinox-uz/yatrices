add_library(YatricesEngine STATIC
    src/errors.cpp
    src/vector.cpp
    src/matrix.cpp
    src/products.cpp
    src/mask.cpp
    src/vec_tools.cpp
    src/matrix_tools.cpp
    src/io.cpp
)
add_library(Yatrices::Engine ALIAS YatricesEngine)

target_include_directories(YatricesEngine PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(YatricesEngine PUBLIC cxx_std_20)
set_target_properties(YatricesEngine PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
target_link_libraries(YatricesEngine PUBLIC Threads::Threads)

target_compile_definitions(YatricesEngine PUBLIC
    YATRICES_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    YATRICES_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    YATRICES_VERSION_PATCH=${PROJECT_VERSION_PATCH}
)

if(YATRICES_DEBUG)
    message(STATUS "Yatrices debug bounds checks: ON")
    target_compile_definitions(YatricesEngine PUBLIC YATRICES_DEBUG)
endif()

if(YATRICES_SPEED)
    target_compile_definitions(YatricesEngine PUBLIC YATRICES_SPEED=YATRICES_SPEED_${YATRICES_SPEED})
endif()

if(MSVC)
    target_compile_options(YatricesEngine PRIVATE /W4)
    if(YATRICES_SPEED STREQUAL "OMP_SIMD")
        target_compile_options(YatricesEngine PUBLIC /openmp:experimental)
    endif()
else()
    target_compile_options(YatricesEngine PRIVATE -Wall -Wextra -Wpedantic)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(YatricesEngine PRIVATE -Wno-pass-failed)
    endif()
    target_compile_options(YatricesEngine PUBLIC -fopenmp-simd)
endif()

if(YATRICES_BUILD_TESTS)
    add_subdirectory(tests)
endif()

if(YATRICES_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
