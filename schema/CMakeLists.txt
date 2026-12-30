idf_component_register(SRCS "${CMAKE_CURRENT_LIST_DIR}/solar_os_espdl_validate.cpp"
    INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/include"
    PRIV_INCLUDE_DIRS "${SOLAROS_ESPDL_FIRMWARE_DIR}/src/services" "${SOLAROS_ESPDL_FIRMWARE_DIR}/include")
