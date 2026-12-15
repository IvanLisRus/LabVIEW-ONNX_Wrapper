cmake_minimum_required(VERSION 3.15)
project(onnx_wrapper VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ONNXRUNTIME_ROOT)
    message(FATAL_ERROR "ONNXRUNTIME_ROOT must be defined")
endif()

add_library(onnx_wrapper SHARED wrapper.cpp)

target_include_directories(onnx_wrapper PRIVATE "${ONNXRUNTIME_ROOT}/include")

if(WIN32)
    target_link_libraries(onnx_wrapper PRIVATE "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")
else()
    target_link_libraries(onnx_wrapper PRIVATE "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
    # Важно для LabVIEW: искать libonnxruntime.so в той же директории, где лежит сама .so
    set_target_properties(onnx_wrapper PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "$ORIGIN"
    )
endif()

set_target_properties(onnx_wrapper PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

