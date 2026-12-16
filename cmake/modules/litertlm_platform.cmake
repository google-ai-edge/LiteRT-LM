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

# Shared platform helpers for LiteRT-LM and package shims (no-ops outside MSVC).
# WARNING: Do not use anything from macros.cmake in this file.

include_guard(GLOBAL)

set(LITERTLM_WINDOWS_SYSTEM_LIBS
    advapi32.lib
    bcrypt.lib
    dbghelp.lib
    dxgi.lib
    gdi32.lib
    iphlpapi.lib
    ntdll.lib
    ole32.lib
    psapi.lib
    shell32.lib
    shlwapi.lib
    synchronization.lib
    userenv.lib
    ws2_32.lib
)

# Normalizes Windows architecture names to "ARM64" or "x64".
function(litertlm_windows_normalize_arch RAW_ARCH OUT_VAR)
    string(TOUPPER "${RAW_ARCH}" _arch)
    if(_arch MATCHES "^(ARM64|AARCH64)$")
        set(${OUT_VAR} "ARM64" PARENT_SCOPE)
    elseif(_arch MATCHES "^(X64|AMD64|X86_64)$")
        set(${OUT_VAR} "x64" PARENT_SCOPE)
    else()
        set(${OUT_VAR} "${RAW_ARCH}" PARENT_SCOPE)
    endif()
endfunction()

# Maps Linux-style target-map archive paths (lib<name>.a) to MSVC .lib names.
# Returns "" to drop archives absent on Windows when sibling .lib files exist
# (disable with LITERTLM_TARGET_MAP_PRUNE_MISSING=OFF). No-op outside MSVC.
function(litertlm_normalize_static_lib_path OUT_VAR LIB_PATH)
    if(NOT MSVC OR NOT "${LIB_PATH}" MATCHES "\\.(a|lib)$")
        set(${OUT_VAR} "${LIB_PATH}" PARENT_SCOPE)
        return()
    endif()

    get_filename_component(_dir "${LIB_PATH}" DIRECTORY)
    get_filename_component(_name "${LIB_PATH}" NAME)
    string(REGEX REPLACE "\\.(a|lib)$" "" _stem "${_name}")
    if(_stem MATCHES "^lib(.+)$")
        set(_bare "${CMAKE_MATCH_1}")
        set(_prefixed "${_stem}")
    else()
        set(_bare "${_stem}")
        set(_prefixed "lib${_stem}")
    endif()

    if(EXISTS "${_dir}/${_bare}.lib")
        set(${OUT_VAR} "${_dir}/${_bare}.lib" PARENT_SCOPE)
        return()
    endif()
    if(EXISTS "${_dir}/${_prefixed}.lib")
        set(${OUT_VAR} "${_dir}/${_prefixed}.lib" PARENT_SCOPE)
        return()
    endif()

    if(NOT DEFINED LITERTLM_TARGET_MAP_PRUNE_MISSING OR LITERTLM_TARGET_MAP_PRUNE_MISSING)
        file(GLOB _siblings LIST_DIRECTORIES false "${_dir}/*.lib")
        if(_siblings)
            message(STATUS
                "[LiteRTLM] ${_name} is not built on this platform; dropping it from the link line.")
            set(${OUT_VAR} "" PARENT_SCOPE)
            return()
        endif()
    endif()

    # Pre-build guess: Protobuf keeps the `lib` prefix on MSVC; final link
    # re-resolves against disk in scripts/windows_write_link_rsp.cmake.
    if(_prefixed MATCHES "^lib(protobuf|protobuf-lite|protoc|upb)$")
        set(${OUT_VAR} "${_dir}/${_prefixed}.lib" PARENT_SCOPE)
    else()
        set(${OUT_VAR} "${_dir}/${_bare}.lib" PARENT_SCOPE)
    endif()
endfunction()

# Sets _LITERTLM_LINK_* variables for MSVC/lld-link in package shims.
macro(litertlm_set_msvc_link_flags)
    set(_LITERTLM_LINK_MULTIDEF "/FORCE:MULTIPLE")
    set(_LITERTLM_LINK_GROUP_START "")
    set(_LITERTLM_LINK_GROUP_END "")
    set(_LITERTLM_LINK_WHOLE_START "")
    set(_LITERTLM_LINK_WHOLE_END "")
    string(REPLACE ";" " " _LITERTLM_SYSLIBS "${LITERTLM_WINDOWS_SYSTEM_LIBS}")
endmacro()
