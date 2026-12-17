cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_STANDARD 20)
project(llt)

set(SOC_VERSION "ascend910b3")
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH} CACHE PATH "ASCEND CANN package installation directory")

include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

set(LLT_PRECISION "FP16" CACHE STRING "Matrix input, factor and trailing update precision")
set_property(CACHE LLT_PRECISION PROPERTY STRINGS FP16 FP32)
if(LLT_PRECISION STREQUAL "FP32")
    set(LLT_DTYPE float32)
elseif(LLT_PRECISION STREQUAL "FP16")
    set(LLT_DTYPE float16)
else()
    message(FATAL_ERROR "LLT_PRECISION must be FP16 or FP32")
endif()
# One 128 KiB L1 slot holds four 128x128 half tiles or two float tiles.
# A cap of two is also useful for running the exact same schedule for both.
set(LLT_MAX_GROUP "4" CACHE STRING "Maximum 128-wide K tiles to merge into a write")
set_property(CACHE LLT_MAX_GROUP PROPERTY STRINGS 2 4)
if(NOT LLT_MAX_GROUP STREQUAL "2" AND NOT LLT_MAX_GROUP STREQUAL "4")
    message(FATAL_ERROR "LLT_MAX_GROUP must be 2 or 4")
endif()
message(STATUS "Cholesky precision: ${LLT_PRECISION}, K group limit: ${LLT_MAX_GROUP}")

set(LLT_SIZE 32 CACHE STRING "Order of the optional generated test")
option(LLT_TRACE_PHASES "Write diagnostic per-endpoint phase counters" OFF)
add_custom_target(gen_data
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_data.py ${LLT_SIZE} --dtype ${LLT_DTYPE}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)

ascendc_library(llt_kernels STATIC llt_custom.cpp)
add_library(_llt_kernels STATIC EXCLUDE_FROM_ALL llt_custom.cpp)
add_library(llt_tiling STATIC llt_custom_tiling.cpp)
add_executable(llt_main main.cpp)

set(SIMULATOR_LIBRARIES ffts mcu_loop mcu_wrapper model_top npu_drv npu_drv_camodel pem_davinci runtime_camodel stars)
add_custom_command(OUTPUT Ascend910C_ffts.toml COMMAND ${CMAKE_COMMAND} -E create_symlink ${ASCEND_CANN_PACKAGE_PATH}/tools/simulator/Ascend910B1/lib/Ascend910C_ffts.toml Ascend910C_ffts.toml)
add_custom_command(OUTPUT Ascend910C_ffts_plus.toml COMMAND ${CMAKE_COMMAND} -E create_symlink ${ASCEND_CANN_PACKAGE_PATH}/tools/simulator/Ascend910B1/lib/Ascend910C_ffts_plus.toml Ascend910C_ffts_plus.toml)
add_custom_command(OUTPUT Ascend910C_model.toml COMMAND ${CMAKE_COMMAND} -E create_symlink ${ASCEND_CANN_PACKAGE_PATH}/tools/simulator/Ascend910B1/lib/Ascend910C_model.toml Ascend910C_model.toml)
add_custom_command(OUTPUT Ascend910C_sim_ffts_plus.toml COMMAND ${CMAKE_COMMAND} -E create_symlink ${ASCEND_CANN_PACKAGE_PATH}/tools/simulator/Ascend910B1/lib/Ascend910C_sim_ffts_plus.toml Ascend910C_sim_ffts_plus.toml)
add_custom_command(OUTPUT Ascend910C_stars_ffts_plus.toml COMMAND ${CMAKE_COMMAND} -E create_symlink ${ASCEND_CANN_PACKAGE_PATH}/tools/simulator/Ascend910B1/lib/Ascend910C_stars_ffts_plus.toml Ascend910C_stars_ffts_plus.toml)
add_custom_command(OUTPUT mcu_latency.toml COMMAND ${CMAKE_COMMAND} -E create_symlink ${ASCEND_CANN_PACKAGE_PATH}/tools/simulator/Ascend910B1/lib/mcu_latency.toml mcu_latency.toml)
add_custom_target(link_toml DEPENDS Ascend910C_ffts.toml Ascend910C_ffts_plus.toml Ascend910C_model.toml Ascend910C_sim_ffts_plus.toml Ascend910C_stars_ffts_plus.toml mcu_latency.toml)

add_executable(llt_simulator EXCLUDE_FROM_ALL main.cpp)
target_link_libraries(llt_simulator PRIVATE ${SIMULATOR_LIBRARIES} llt_kernels llt_tiling)
add_dependencies(llt_simulator link_toml)

ascendc_compile_options(llt_kernels PRIVATE "-Wno-deprecated-declarations")
if(LLT_PRECISION STREQUAL "FP32")
    ascendc_compile_options(llt_kernels PRIVATE "-DLLT_FP32")
    target_compile_definitions(llt_tiling PUBLIC LLT_FP32)
    target_compile_definitions(_llt_kernels PRIVATE LLT_FP32)
endif()
if(LLT_MAX_GROUP STREQUAL "2")
    ascendc_compile_options(llt_kernels PRIVATE "-DLLT_PAIR_UPDATES")
    target_compile_definitions(llt_tiling PUBLIC LLT_PAIR_UPDATES)
    target_compile_definitions(_llt_kernels PRIVATE LLT_PAIR_UPDATES)
endif()
if(LLT_TRACE_PHASES)
    ascendc_compile_options(llt_kernels PRIVATE "-DLLT_TRACE_PHASES")
    target_compile_definitions(llt_main PRIVATE LLT_TRACE_PHASES)
    target_compile_definitions(llt_simulator PRIVATE LLT_TRACE_PHASES)
endif()

add_executable(test_llt_schedule EXCLUDE_FROM_ALL tests/test_llt_schedule.cpp)
target_include_directories(test_llt_schedule PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_llt_schedule PRIVATE llt_tiling)

ascendc_include_directories(llt_kernels PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)

target_compile_definitions(_llt_kernels PRIVATE DUMMY)
target_include_directories(_llt_kernels PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw/impl ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw/interface ${ASCEND_CANN_PACKAGE_PATH}/tools/tikicpulib/lib/include)

target_link_libraries(llt_main PRIVATE llt_kernels llt_tiling)
