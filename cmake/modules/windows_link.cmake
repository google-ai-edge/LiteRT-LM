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

# MSVC/lld-link executable linking via a build-time response file so ExternalProject
# archives can be resolved on disk and LiteRT-LM archives linked with /WHOLEARCHIVE.

include_guard(GLOBAL)

set(_litertlm_export_litert_symbols_default OFF)
if(QAIRT_HEADERS_DIR)
    set(_litertlm_export_litert_symbols_default ON)
endif()
option(LITERTLM_WINDOWS_EXPORT_LITERT_SYMBOLS
    "Export LiteRt C API symbols from the executable via windows_exported_symbols.def"
    ${_litertlm_export_litert_symbols_default})

function(_litertlm_windows_append_spec SPEC_VAR MODE)
    set(_spec "${${SPEC_VAR}}")
    foreach(_group IN LISTS ARGN)
        separate_arguments(_paths NATIVE_COMMAND "${_group}")
        foreach(_path IN LISTS _paths)
            if(NOT "${_path}" STREQUAL "")
                string(APPEND _spec "${MODE}|${_path}\n")
            endif()
        endforeach()
    endforeach()
    set(${SPEC_VAR} "${_spec}" PARENT_SCOPE)
endfunction()

# Links TARGET with /WHOLEARCHIVE for WHOLE lists and on-demand linking for LIBS,
# resolving actual .lib paths at build time via scripts/windows_write_link_rsp.cmake.
function(litertlm_windows_link_executable TARGET)
    cmake_parse_arguments(PARSE_ARGV 1 _LINK "" "" "WHOLE;LIBS;DEPENDS")

    set(_spec "")
    _litertlm_windows_append_spec(_spec "WHOLE" ${_LINK_WHOLE})
    _litertlm_windows_append_spec(_spec "LIB" ${_LINK_LIBS})

    set(_spec_file "${CMAKE_BINARY_DIR}/${TARGET}.link_spec.txt")
    set(_rsp_file "${CMAKE_BINARY_DIR}/${TARGET}.link_libs.rsp")
    set(_stamp_file "${CMAKE_BINARY_DIR}/${TARGET}.link_libs.stamp")
    file(GENERATE OUTPUT "${_spec_file}" CONTENT "${_spec}")

    add_custom_target(${TARGET}_link_inputs
        COMMAND ${CMAKE_COMMAND}
            "-DSPEC_FILE=${_spec_file}"
            "-DRSP_FILE=${_rsp_file}"
            "-DSTAMP_FILE=${_stamp_file}"
            -P "${LITERTLM_SCRIPTS_DIR}/windows_write_link_rsp.cmake"
        BYPRODUCTS "${_rsp_file}" "${_stamp_file}"
        COMMENT "[LiteRTLM] Resolving link inputs for ${TARGET}"
        VERBATIM
    )
    foreach(_dep IN LISTS _LINK_DEPENDS)
        if(TARGET ${_dep})
            add_dependencies(${TARGET}_link_inputs ${_dep})
        endif()
    endforeach()
    add_dependencies(${TARGET} ${TARGET}_link_inputs)

    set_property(TARGET ${TARGET} APPEND PROPERTY LINK_DEPENDS "${_stamp_file}")
    target_link_options(${TARGET} PRIVATE
        "/FORCE:MULTIPLE"
        "@${_rsp_file}"
    )

    if(LITERTLM_WINDOWS_EXPORT_LITERT_SYMBOLS)
        target_link_options(${TARGET} PRIVATE
            "/DEF:${LITERTLM_LITERT_SRC_DIR}/c/windows_exported_symbols.def")
    endif()

    target_link_libraries(${TARGET} PRIVATE ${LITERTLM_WINDOWS_SYSTEM_LIBS})
endfunction()
