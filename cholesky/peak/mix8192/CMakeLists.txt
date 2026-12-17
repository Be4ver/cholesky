cmake_minimum_required(VERSION 3.16)
set(CMAKE_CXX_STANDARD 20)
project(llt LANGUAGES C CXX)

set(SOC_VERSION "ascend910b3")
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH} CACHE PATH "CANN toolkit path")
if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    message(FATAL_ERROR "Source the CANN environment before running cmake")
endif()
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

# The descriptor width, GM packing and kernel are a single ABI.
if(DEFINED LLT_PRECISION AND NOT LLT_PRECISION STREQUAL "FP32")
    message(FATAL_ERROR "Input and output must be FP32")
endif()
if(DEFINED LLT_MAX_GROUP AND NOT LLT_MAX_GROUP STREQUAL "3")
    message(FATAL_ERROR "The compiled layout requires a maximum K group of 3")
endif()
option(LLT_TRACE_PHASES "Write separate diagnostic per-endpoint cycle counters" OFF)
set(LLT_SIZE 512 CACHE STRING "Order for the optional gen_data target")
add_custom_target(gen_data
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_data.py ${LLT_SIZE} --dtype float32
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)

ascendc_library(llt_kernels STATIC llt_custom.cpp)
ascendc_include_directories(llt_kernels PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
ascendc_compile_options(llt_kernels PRIVATE "-Wno-deprecated-declarations")
add_library(llt_tiling STATIC llt_custom_tiling.cpp)
add_executable(llt_main main.cpp)
target_link_libraries(llt_main PRIVATE llt_kernels llt_tiling)

if(LLT_TRACE_PHASES)
    ascendc_compile_options(llt_kernels PRIVATE "-DLLT_TRACE_PHASES")
    target_compile_definitions(llt_main PRIVATE LLT_TRACE_PHASES)
endif()

add_executable(test_llt_schedule EXCLUDE_FROM_ALL tests/test_llt_schedule.cpp)
target_include_directories(test_llt_schedule PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_llt_schedule PRIVATE llt_tiling)
enable_testing()
add_test(NAME check_schedule COMMAND test_llt_schedule)

# A single dependency graph avoids rebuilding the AscendC library per executable.
add_custom_target(llt_all DEPENDS llt_main test_llt_schedule)
