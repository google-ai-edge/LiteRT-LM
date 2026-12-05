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

# Windows helpers for fetch_content.cmake: forces static libs + /MD CRT and
# wires the bundled zlib target for FindZLIB in libpng/minizip.

include("${CMAKE_CURRENT_LIST_DIR}/litertlm_platform.cmake")

set(WITH_STATIC_CRT OFF CACHE BOOL "ANTLR: use /MD runtime" FORCE)
set(ANTLR_BUILD_SHARED OFF CACHE BOOL "ANTLR: static runtime only" FORCE)
set(KISSFFT_STATIC ON CACHE BOOL "KissFFT: build static library" FORCE)
# libpng sets cmake_minimum_required(3.1) (CMP0077=OLD), so non-cache variables
# are cleared by its option() calls unless pre-seeded in the cache.
set(PNG_SHARED OFF CACHE BOOL "LibPNG: static library only" FORCE)
set(PNG_TESTS OFF CACHE BOOL "LibPNG: disable tests" FORCE)
set(PNG_EXECUTABLES OFF CACHE BOOL "LibPNG: disable executables" FORCE)

# Use portable C in LibPNG on Windows ARM64 (avoids cl.exe NEON issues).
litertlm_windows_normalize_arch("${CMAKE_SYSTEM_PROCESSOR}" _litertlm_win_proc_arch)
litertlm_windows_normalize_arch("${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" _litertlm_win_cc_arch)
if(_litertlm_win_proc_arch STREQUAL "ARM64" OR _litertlm_win_cc_arch STREQUAL "ARM64")
  set(PNG_ARM_NEON "off" CACHE STRING "LibPNG: portable C on Windows ARM64" FORCE)
endif()

# Stages zlib.h + generated zconf.h into a single include directory, caches
# ZLIB_LIBRARY/ZLIB_INCLUDE_DIR so FindZLIB in subprojects with CMP0126=OLD
# (libpng, minizip) resolves to bundled zlib, and creates the ZLIB::ZLIB alias.
macro(litertlm_windows_setup_zlib)
  set(LITERTLM_WINDOWS_ZLIB_TARGET "")
  if(TARGET zlibstatic)
    set(LITERTLM_WINDOWS_ZLIB_TARGET zlibstatic)
  elseif(TARGET zlib)
    set(LITERTLM_WINDOWS_ZLIB_TARGET zlib)
  endif()

  if(LITERTLM_WINDOWS_ZLIB_TARGET)
    FetchContent_GetProperties(zlib_lib
      SOURCE_DIR LITERTLM_WINDOWS_ZLIB_SOURCE_DIR
      BINARY_DIR LITERTLM_WINDOWS_ZLIB_BINARY_DIR)
    # FindZLIB overwrites ZLIB_INCLUDE_DIRS with ZLIB_INCLUDE_DIR, which would
    # drop BINARY_DIR (where zlib generates zconf.h). Stage both headers together
    # in a single include dir so FindZLIB and target includes always find zconf.h.
    set(LITERTLM_WINDOWS_ZLIB_INCLUDE_DIR "${LITERTLM_WINDOWS_ZLIB_BINARY_DIR}/litertlm_include")
    file(MAKE_DIRECTORY "${LITERTLM_WINDOWS_ZLIB_INCLUDE_DIR}")
    file(COPY_FILE
      "${LITERTLM_WINDOWS_ZLIB_SOURCE_DIR}/zlib.h"
      "${LITERTLM_WINDOWS_ZLIB_INCLUDE_DIR}/zlib.h"
      ONLY_IF_DIFFERENT)
    if(EXISTS "${LITERTLM_WINDOWS_ZLIB_BINARY_DIR}/zconf.h")
      file(COPY_FILE
        "${LITERTLM_WINDOWS_ZLIB_BINARY_DIR}/zconf.h"
        "${LITERTLM_WINDOWS_ZLIB_INCLUDE_DIR}/zconf.h"
        ONLY_IF_DIFFERENT)
    elseif(EXISTS "${LITERTLM_WINDOWS_ZLIB_SOURCE_DIR}/zconf.h")
      file(COPY_FILE
        "${LITERTLM_WINDOWS_ZLIB_SOURCE_DIR}/zconf.h"
        "${LITERTLM_WINDOWS_ZLIB_INCLUDE_DIR}/zconf.h"
        ONLY_IF_DIFFERENT)
    endif()
    target_include_directories(${LITERTLM_WINDOWS_ZLIB_TARGET} PUBLIC
      "${LITERTLM_WINDOWS_ZLIB_INCLUDE_DIR}")
    if(NOT TARGET ZLIB::ZLIB)
      add_library(ZLIB::ZLIB ALIAS ${LITERTLM_WINDOWS_ZLIB_TARGET})
    endif()
    set(ZLIB_LIBRARY "${LITERTLM_WINDOWS_ZLIB_TARGET}" CACHE STRING
      "Bundled zlib target for Windows" FORCE)
    set(ZLIB_INCLUDE_DIR "${LITERTLM_WINDOWS_ZLIB_INCLUDE_DIR}" CACHE PATH
      "Bundled zlib include directory for Windows" FORCE)
    set(ZLIB_LIBRARIES "${LITERTLM_WINDOWS_ZLIB_TARGET}")
    set(ZLIB_INCLUDE_DIRS "${LITERTLM_WINDOWS_ZLIB_INCLUDE_DIR}")
    message(STATUS "[LiteRTLM] find_package(ZLIB) resolves to bundled '${LITERTLM_WINDOWS_ZLIB_TARGET}'")
  else()
    message(WARNING "[LiteRTLM] zlib defined neither 'zlibstatic' nor 'zlib'; find_package(ZLIB) will fail.")
  endif()
endmacro()
