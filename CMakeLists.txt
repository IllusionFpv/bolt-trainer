# SPDX-FileCopyrightText: 2026 IllusionFpv
# Bolt, a trainer for parametric NAMs. SPDX-License-Identifier: GPL-3.0-only
cmake_minimum_required(VERSION 3.19)
project(bolt VERSION 0.3.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Windows: a program that runs without installing the Visual C++ runtime
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(CPUGRAD_BUILD_TESTS OFF CACHE BOOL "")
set(CPUGRAD_GPU ON CACHE STRING "")
add_subdirectory(deps/cpugrad cpugrad EXCLUDE_FROM_ALL)

# Linux: a program to give to others, for any processor with AVX2 (like on Windows) and with the C++ library inside
option(BOLT_PORTABLE "Linux: build for x86-64-v3 instead of this machine, and link the C++ library statically" OFF)

add_library(pnam_core INTERFACE)
target_include_directories(pnam_core INTERFACE core)
target_link_libraries(pnam_core INTERFACE gpugrad)
if (BOLT_PORTABLE AND NOT MSVC)
    target_compile_options(pnam_core INTERFACE -march=x86-64-v3)
    target_link_options(pnam_core INTERFACE -static-libstdc++ -static-libgcc -s)
elseif (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    if (MSVC)
        target_compile_options(pnam_core INTERFACE /arch:AVX2)
    else()
        target_compile_options(pnam_core INTERFACE -march=native)
    endif()
endif()

add_executable(a2_step tests/a2_step.cpp)
target_link_libraries(a2_step PRIVATE pnam_core)

add_executable(dual_step tests/dual_step.cpp)
target_link_libraries(dual_step PRIVATE pnam_core)

add_executable(bolt cli/bolt.cpp)
target_link_libraries(bolt PRIVATE pnam_core)
target_compile_definitions(bolt PRIVATE BOLT_VERSION="${PROJECT_VERSION}")
# next to the program: the stimulus for the loudness in the metadata
configure_file(resources/loudness_input.wav ${CMAKE_CURRENT_BINARY_DIR}/loudness_input.wav COPYONLY)
# and the sounds of the screen
configure_file(resources/sound_best.wav ${CMAKE_CURRENT_BINARY_DIR}/sound_best.wav COPYONLY)
configure_file(resources/sound_finished.wav ${CMAKE_CURRENT_BINARY_DIR}/sound_finished.wav COPYONLY)
configure_file(resources/sound_riff.wav ${CMAKE_CURRENT_BINARY_DIR}/sound_riff.wav COPYONLY)

# bolt-gui: a window over bolt, which it runs as a separate program. For now only on Windows
if (WIN32)
    add_executable(bolt-gui WIN32 gui/main_win32.cpp gui/system_win32.cpp gui/app.cpp gui/bolt-gui.rc
        deps/imgui/imgui.cpp deps/imgui/imgui_draw.cpp deps/imgui/imgui_tables.cpp deps/imgui/imgui_widgets.cpp
        deps/imgui/backends/imgui_impl_win32.cpp deps/imgui/backends/imgui_impl_dx11.cpp)
    target_include_directories(bolt-gui PRIVATE deps/imgui deps/imgui/backends deps/cpugrad/deps/NeuralAudio/deps/json)
    target_compile_definitions(bolt-gui PRIVATE UNICODE _UNICODE)
    target_link_libraries(bolt-gui PRIVATE d3d11 dxgi d3dcompiler dwmapi ole32 shell32 gdi32 imm32)
endif()
