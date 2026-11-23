# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Windows host configuration for the root orchestrator (Ninja + VS dev shell).

include("${CMAKE_CURRENT_LIST_DIR}/litertlm_platform.cmake")

get_property(_litertlm_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_litertlm_multi_config)
    message(FATAL_ERROR
        "[LiteRTLM] The '${CMAKE_GENERATOR}' generator is not supported on Windows. "
        "Use Ninja from a Visual Studio developer shell, e.g.\n"
        "  cmake --preset windows-arm64   (or windows-x64)")
endif()

# Rust MSVC targets link /MD (MultiThreadedDLL); keep C++ builds aligned.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()
if(NOT CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL" CACHE STRING
        "MSVC runtime library; must stay MultiThreadedDLL to link Rust" FORCE)
endif()
if(NOT CMAKE_MSVC_RUNTIME_LIBRARY STREQUAL "MultiThreadedDLL")
    message(WARNING
        "[LiteRTLM] CMAKE_MSVC_RUNTIME_LIBRARY=${CMAKE_MSVC_RUNTIME_LIBRARY}: Rust "
        "targets link MultiThreadedDLL (/MD); mixing runtimes usually fails at link time.")
endif()

set(_litertlm_win_generator_args "-G" "${CMAKE_GENERATOR}")
if(CMAKE_MAKE_PROGRAM)
    list(APPEND _litertlm_win_generator_args "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
endif()

set(_litertlm_win_msvc_args
    ${_litertlm_win_generator_args}
    "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
    "-DCMAKE_MSVC_RUNTIME_LIBRARY=${CMAKE_MSVC_RUNTIME_LIBRARY}"
    "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW"
)

# MSVC flags mirroring `build:windows` in .bazelrc; append user-supplied flags.
set(_litertlm_msvc_defines
    "/DNOMINMAX /D_USE_MATH_DEFINES /D_CRT_SECURE_NO_WARNINGS /D_ENABLE_EXTENDED_ALIGNED_STORAGE")
string(STRIP
    "/DWIN32 /D_WINDOWS /EHsc /W0 /utf-8 /bigobj /Zc:__cplusplus ${_litertlm_msvc_defines} ${CMAKE_CXX_FLAGS}"
    _litertlm_msvc_cxx_flags)
string(STRIP
    "/DWIN32 /D_WINDOWS /W0 /utf-8 ${_litertlm_msvc_defines} ${CMAKE_C_FLAGS}"
    _litertlm_msvc_c_flags)
set(_litertlm_msvc_flag_args
    "-DCMAKE_CXX_FLAGS=${_litertlm_msvc_cxx_flags}"
    "-DCMAKE_C_FLAGS=${_litertlm_msvc_c_flags}"
)

list(APPEND LITERTLM_PREBUILD_PLATFORM_ARGS ${_litertlm_win_msvc_args})
set(LITERTLM_PREBUILD_CXX_FLAGS_ARGS ${_litertlm_msvc_flag_args})

# Keep nested ExternalProject paths short to avoid Windows MAX_PATH (260 chars).
set(LITERTLM_PREBUILD_EXTERNAL_PROJECT_DIR "${CMAKE_CURRENT_BINARY_DIR}/ext")
if(LITERTLM_CROSSCOMPILING)
    list(APPEND LITERTLM_TARGET_PLATFORM_ARGS
        "-DLITERTLM_EXTERNAL_PROJECT_BIN_DIR=${CMAKE_CURRENT_BINARY_DIR}/xt")
endif()

# Normalize backslashes in user-supplied paths forwarded into generated CMake args.
foreach(_litertlm_path_var CMAKE_TOOLCHAIN_FILE LITERTLM_HOST_PROTOC LITERTLM_HOST_FLATC QAIRT_HEADERS_DIR)
    if(DEFINED ${_litertlm_path_var} AND NOT "${${_litertlm_path_var}}" STREQUAL "")
        file(TO_CMAKE_PATH "${${_litertlm_path_var}}" _litertlm_path_value)
        set(${_litertlm_path_var} "${_litertlm_path_value}" CACHE PATH "" FORCE)
    endif()
endforeach()

list(APPEND LITERTLM_TARGET_PLATFORM_ARGS ${_litertlm_win_msvc_args})
set(LITERTLM_TARGET_CXX_FLAGS_ARGS ${_litertlm_msvc_flag_args})

# --- Target architecture ---
set(LITERTLM_WINDOWS_TARGET_ARCH "" CACHE STRING
    "Windows target architecture: ARM64 or x64. Empty detects it from the developer shell.")

litertlm_windows_normalize_arch("$ENV{VSCMD_ARG_TGT_ARCH}" _litertlm_shell_arch)
litertlm_windows_normalize_arch("${LITERTLM_WINDOWS_TARGET_ARCH}" _litertlm_target_arch)
if(NOT _litertlm_target_arch)
    if(CMAKE_TOOLCHAIN_FILE AND CMAKE_SYSTEM_PROCESSOR)
        litertlm_windows_normalize_arch("${CMAKE_SYSTEM_PROCESSOR}" _litertlm_target_arch)
    elseif(_litertlm_shell_arch)
        set(_litertlm_target_arch "${_litertlm_shell_arch}")
    else()
        litertlm_windows_normalize_arch("${CMAKE_HOST_SYSTEM_PROCESSOR}" _litertlm_target_arch)
    endif()
endif()

if(NOT _litertlm_target_arch MATCHES "^(ARM64|x64)$")
    message(FATAL_ERROR
        "[LiteRTLM] Unsupported Windows target architecture '${_litertlm_target_arch}'. "
        "Set -DLITERTLM_WINDOWS_TARGET_ARCH=ARM64 or x64.")
endif()

if(NOT _litertlm_shell_arch)
    message(WARNING
        "[LiteRTLM] VSCMD_ARG_TGT_ARCH is not set: this does not look like a Visual Studio "
        "developer shell. Run vcvarsall.bat for ${_litertlm_target_arch} first so that cl, "
        "link, rc and mt for the target are on PATH.")
elseif(NOT _litertlm_shell_arch STREQUAL _litertlm_target_arch)
    message(FATAL_ERROR
        "[LiteRTLM] This developer shell targets ${_litertlm_shell_arch} but the build targets "
        "${_litertlm_target_arch}. Open a shell for the target first:\n"
        "  x64:   vcvarsall.bat amd64\n"
        "  ARM64: vcvarsall.bat arm64 (Windows ARM64 device) or amd64_arm64 (x64 host)")
endif()
message(STATUS "[LiteRTLM] Windows target architecture: ${_litertlm_target_arch}")

# --- Rust target ---
set(LITERTLM_RUST_TARGET "" CACHE STRING
    "Rust target triple (e.g. aarch64-pc-windows-msvc). Empty follows the target architecture.")
if(NOT LITERTLM_RUST_TARGET)
    if(_litertlm_target_arch STREQUAL "ARM64")
        set(_litertlm_rust_target "aarch64-pc-windows-msvc")
    else()
        set(_litertlm_rust_target "x86_64-pc-windows-msvc")
    endif()
else()
    set(_litertlm_rust_target "${LITERTLM_RUST_TARGET}")
endif()

list(APPEND LITERTLM_TARGET_PLATFORM_ARGS
    "-DLITERTLM_WINDOWS_TARGET_ARCH=${_litertlm_target_arch}"
    "-DLITERTLM_RUST_TARGET=${_litertlm_rust_target}"
)

if(DEFINED LITERTLM_WINDOWS_EXPORT_LITERT_SYMBOLS)
    list(APPEND LITERTLM_TARGET_PLATFORM_ARGS
        "-DLITERTLM_WINDOWS_EXPORT_LITERT_SYMBOLS=${LITERTLM_WINDOWS_EXPORT_LITERT_SYMBOLS}")
endif()

# --- Host vs. target ARM64 validation ---
set(_litertlm_host_is_arm64 FALSE)
if("$ENV{PROCESSOR_ARCHITECTURE}" STREQUAL "ARM64"
   OR "$ENV{PROCESSOR_ARCHITEW6432}" STREQUAL "ARM64")
    set(_litertlm_host_is_arm64 TRUE)
endif()

if(_litertlm_target_arch STREQUAL "ARM64")
    if(NOT CMAKE_TOOLCHAIN_FILE)
        message(FATAL_ERROR
            "[LiteRTLM] A Windows ARM64 build needs the ARM64 toolchain file so that every "
            "dependency sees CMAKE_SYSTEM_PROCESSOR=ARM64. Use\n"
            "  cmake --preset windows-arm64\n"
            "or add -DCMAKE_TOOLCHAIN_FILE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/toolchains/litertlm_windows_arm64.toolchain.cmake")
    endif()

    if(NOT _litertlm_host_is_arm64)
        # Cross-compiling ARM64 on an x64 host: require prebuilt host protoc/flatc.
        foreach(_litertlm_tool PROTOC FLATC)
            if(NOT LITERTLM_HOST_${_litertlm_tool} OR NOT EXISTS "${LITERTLM_HOST_${_litertlm_tool}}")
                message(FATAL_ERROR
                    "[LiteRTLM] Cross compiling for Windows ARM64 on an x64 host needs host "
                    "tools: LITERTLM_HOST_${_litertlm_tool}='${LITERTLM_HOST_${_litertlm_tool}}' "
                    "does not exist.\nBuild them once from an x64 developer shell "
                    "(vcvarsall.bat amd64):\n"
                    "  cmake --preset windows-x64\n"
                    "  cmake --build cmake/build/windows-x64 --target prebuild\n"
                    "then configure from the ARM64 shell (vcvarsall.bat amd64_arm64) with\n"
                    "  -DLITERTLM_HOST_PROTOC=<repo>/cmake/build/windows-x64/ext/protobuf/install/bin/protoc.exe\n"
                    "  -DLITERTLM_HOST_FLATC=<repo>/cmake/build/windows-x64/ext/flatbuffers/install/bin/flatc.exe")
            endif()
        endforeach()
        set(LITERTLM_PREBUILD_TARGETS "")
        message(STATUS "[LiteRTLM] Cross compiling for Windows ARM64; host tools:")
        message(STATUS "[LiteRTLM]   protoc: ${LITERTLM_HOST_PROTOC}")
        message(STATUS "[LiteRTLM]   flatc:  ${LITERTLM_HOST_FLATC}")
    endif()
elseif(_litertlm_host_is_arm64)
    message(WARNING
        "[LiteRTLM] Building x64 binaries on a Windows ARM64 host is not covered by the "
        "presets: dependencies that read CMAKE_SYSTEM_PROCESSOR may select ARM64 sources.")
endif()
