cmake_minimum_required(VERSION 3.15)
project(onnx_wrapper VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Определяем ONNX Runtime путь (будет передаваться из workflow)
if(NOT DEFINED ONNXRUNTIME_ROOT)
    message(FATAL_ERROR "ONNXRUNTIME_ROOT must be defined")
endif()

# Создаём библиотеку
add_library(onnx_wrapper SHARED wrapper.cpp)

# Подключаем заголовки ONNX Runtime
target_include_directories(onnx_wrapper PRIVATE ${ONNXRUNTIME_ROOT}/include)

# Линкуем с ONNX Runtime
if(WIN32)
    target_link_libraries(onnx_wrapper PRIVATE ${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib)
else()
    target_link_libraries(onnx_wrapper PRIVATE ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so)
endif()

# Экспортируем символы
set_target_properties(onnx_wrapper PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)
