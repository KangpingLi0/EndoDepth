cmake_minimum_required(VERSION 3.16)
project(Endodepth VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

# Find Qt6 first, fallback to Qt5
find_package(Qt6 COMPONENTS Widgets Concurrent QUIET)
if(Qt6_FOUND)
    message(STATUS "Using Qt6")
    set(QT_LIBS Qt6::Widgets Qt6::Concurrent)
else()
    find_package(Qt5 COMPONENTS Widgets Concurrent REQUIRED)
    message(STATUS "Using Qt5")
    set(QT_LIBS Qt5::Widgets Qt5::Concurrent)
endif()

# Find OpenCV
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")

# Find CUDA Toolkit (preferred for runtime linking)
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
    message(STATUS "Using CUDAToolkit: ${CUDAToolkit_VERSION}")
else()
    # Fallback for older Jetson environments
    find_package(CUDA REQUIRED)
    message(STATUS "CUDA version: ${CUDA_VERSION}")
endif()

# TensorRT - Jetson AGX Orin paths
set(TENSORRT_INCLUDE_DIRS "/usr/include/aarch64-linux-gnu" CACHE PATH "TensorRT include directory")
set(TENSORRT_LIB_DIR "/usr/lib/aarch64-linux-gnu" CACHE PATH "TensorRT library directory")

# Find TensorRT libraries
find_library(NVINFER_LIB nvinfer HINTS ${TENSORRT_LIB_DIR})
find_library(NVONNXPARSER_LIB nvonnxparser HINTS ${TENSORRT_LIB_DIR})
find_library(NVINFER_PLUGIN_LIB nvinfer_plugin HINTS ${TENSORRT_LIB_DIR})

if(NOT NVINFER_LIB)
    message(FATAL_ERROR "Could not find nvinfer library")
endif()

message(STATUS "TensorRT nvinfer: ${NVINFER_LIB}")

# Source files
set(SOURCES
    src/main.cpp
    src/MainWindow.cpp
    src/Worker.cpp
    src/trt/TrtEngine.cpp
    src/pipeline/Pipeline.cpp
    src/pipeline/PolypSize.cpp
    src/utils/ImagePreprocess.cpp
    src/utils/MaskPostprocess.cpp
    src/utils/JsonConfig.cpp
)

set(HEADERS
    src/MainWindow.h
    src/Worker.h
    src/trt/TrtEngine.h
    src/pipeline/Pipeline.h
    src/pipeline/PolypSize.h
    src/utils/ImagePreprocess.h
    src/utils/MaskPostprocess.h
    src/utils/JsonConfig.h
)

# Create executable
add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})

# Include directories
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIRS}
)

# Link libraries
target_link_libraries(${PROJECT_NAME} PRIVATE
    ${QT_LIBS}
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    CUDA::cudart
    ${NVINFER_LIB}
    ${NVINFER_PLUGIN_LIB}
)

# Copy models directory to build (optional, for convenience)
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink
    ${CMAKE_SOURCE_DIR}/models
    $<TARGET_FILE_DIR:${PROJECT_NAME}>/models
    COMMENT "Creating symlink to models directory"
)

# Install
install(TARGETS ${PROJECT_NAME} DESTINATION bin)
install(DIRECTORY models/ DESTINATION share/${PROJECT_NAME}/models)
