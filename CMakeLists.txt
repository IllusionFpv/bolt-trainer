# Trainer snello per i NAM parametrici (docs/studio.md, "Trainer snello"). SPDX-License-Identifier: GPL-3.0-only
cmake_minimum_required(VERSION 3.19)
project(pnam_trainer CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CPUGRAD_BUILD_TESTS OFF CACHE BOOL "")
set(CPUGRAD_GPU ON CACHE STRING "")
add_subdirectory(deps/cpugrad cpugrad EXCLUDE_FROM_ALL)

add_library(pnam_core INTERFACE)
target_include_directories(pnam_core INTERFACE core)
target_link_libraries(pnam_core INTERFACE gpugrad)
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    if (MSVC)
        target_compile_options(pnam_core INTERFACE /arch:AVX2)
    else()
        target_compile_options(pnam_core INTERFACE -march=native)
    endif()
endif()

add_executable(a2_step tests/a2_step.cpp)
target_link_libraries(a2_step PRIVATE pnam_core)

add_executable(a2_bench tests/a2_bench.cpp)
add_executable(dual_step tests/dual_step.cpp)
target_link_libraries(a2_bench PRIVATE pnam_core)
target_link_libraries(dual_step PRIVATE pnam_core)

add_executable(pnam_train cli/pnam_train.cpp)
target_link_libraries(pnam_train PRIVATE pnam_core)
# accanto al programma: lo stimolo per la loudness dei metadati
configure_file(resources/loudness_input.wav ${CMAKE_CURRENT_BINARY_DIR}/loudness_input.wav COPYONLY)
