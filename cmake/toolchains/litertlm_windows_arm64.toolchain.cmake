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

# Windows ARM64 toolchain for the `windows-arm64` preset. Started from a Visual
# Studio ARM64 developer shell (`vcvarsall.bat arm64` or `amd64_arm64`), so `cl`
# on PATH already targets ARM64; this file tells CMake and subprojects (XNNPACK,
# cpuinfo, ruy, libpng) that the target processor is ARM64. Do not set
# CMAKE_{C,CXX}_COMPILER_TARGET here: Corrosion reads it when cross-compiling
# and forwards a Clang-only `--target=` flag to MSVC `link.exe`.

set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR ARM64)
if(NOT CMAKE_SYSTEM_VERSION)
    set(CMAKE_SYSTEM_VERSION 10.0)
endif()

# Host programs (python, java, cargo, git) come from the build machine.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
