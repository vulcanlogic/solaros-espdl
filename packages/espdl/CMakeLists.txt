cmake_minimum_required(VERSION 3.16)
project(solaros_espdl_library NONE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(NOT IDF_TARGET)
    set(IDF_TARGET esp32s3)
endif()
set(SOLAROS_ESPDL_ENVIRONMENT "" CACHE STRING "Override the target's SDK build environment")
if(SOLAROS_ESPDL_ENVIRONMENT)
    set(environment_args --environment "${SOLAROS_ESPDL_ENVIRONMENT}")
endif()
if(NOT SOLAROS_FIRMWARE_PROJECT_DIR)
    get_filename_component(SOLAROS_FIRMWARE_PROJECT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../solar_os" ABSOLUTE)
endif()
add_custom_target(typed_elf ALL
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/build.py"
        --firmware-project "${SOLAROS_FIRMWARE_PROJECT_DIR}"
        --target "${IDF_TARGET}" ${environment_args} --output "${CMAKE_CURRENT_BINARY_DIR}"
    VERBATIM)
