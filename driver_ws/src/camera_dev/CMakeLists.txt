cmake_minimum_required(VERSION 3.8)  # ROS 2 要求至少 CMake 3.5
project(camera_dev)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# amd64 mdc xavier or orin
if (DEFINED PLATFORM AND NOT ${PLATFORM} STREQUAL "")
    set(PLATFORM ${PLATFORM})
else ()
    set(PLATFORM "orin")
endif()
string(TOLOWER ${PLATFORM} ${PLATFORM})
message(STATUS "Compile on platform: ${PLATFORM}")
# 仅在 Debug 模式下添加编译选项
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_compile_options(-Wall -Wextra -Wpedantic -g)
else()
  add_compile_options(-O2)
endif()

# 查找依赖包
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(image_transport REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(PkgConfig REQUIRED)
# rmw_fastrtps_cpp is optional, use rmw_implementation instead for better compatibility
# find_package(rmw_fastrtps_cpp REQUIRED)

file(GLOB OpenCV_LIBS "/usr/local/lib/libopencv_*.so.4.5.2")
set(OpenCV_INCLUDE_DIRS /usr/local/include/opencv4)
include_directories(${OpenCV_INCLUDE_DIRS})
# message(STATUS "Found OpenCV libraries: ${OpenCV_LIBS}")
# if (${PLATFORM} STREQUAL "orin")
#   message("--- OpenCV searching for version 4.5 on ${PLATFORM}")
#   find_package(OpenCV 4.5 REQUIRED)
#   set(OpenCV_LIBS libopencv_calib3d.so.4.5;libopencv_core.so.4.5;libopencv_dnn.so.4.5;libopencv_features2d.so.4.5;libopencv_flann.so.4.5;libopencv_gapi.so.4.5;libopencv_highgui.so.4.5;libopencv_imgcodecs.so.4.5;libopencv_imgproc.so.4.5;libopencv_ml.so.4.5;libopencv_objdetect.so.4.5;libopencv_photo.so.4.5;libopencv_stitching.so.4.5;libopencv_video.so.4.5;libopencv_videoio.so.4.5)
#   set(OpenCV_LIBRARIES ${OpenCV_LIBS})
# else()
#   # 如果是focal或jammy，则使用opencv4.2
#   if (${OS_CODENAME} STREQUAL "focal" OR ${OS_CODENAME} STREQUAL "jammy")
#       message("--- OpenCV searching for version 4.2 on ${PLATFORM}")
#       find_package(OpenCV 4.2 REQUIRED)
#   else()
#       message("--- OpenCV searching for version 3.3 on ${PLATFORM}")
#       find_package(OpenCV 3 REQUIRED)
#   endif()
# endif()
# message(STATUS "OpenCV version: ${OpenCV_VERSION}")
# include_directories(${OpenCV_INCLUDE_DIRS})
# message(STATUS "OpenCV_LIBS ${OpenCV_LIBS}")
# message(STATUS "OpenCV_LIBRARIES ${OpenCV_LIBRARIES}")
# find_package(OpenCV 4.2 REQUIRED)
# include_directories(${OpenCV_INCLUDE_DIRS})
pkg_check_modules(GSTREAMER REQUIRED gstreamer-1.0 gstreamer-app-1.0 gstreamer-base-1.0)

# Optional Jetson zero-copy backend. The ordinary GStreamer backend remains
# buildable on development machines where Jetson Multimedia API is absent.
find_path(JETSON_MULTIMEDIA_INCLUDE_DIR
  NAMES NvBufSurface.h
  HINTS
    /usr/src/jetson_multimedia_api/include
    /usr/include/aarch64-linux-gnu/nvidia
)
find_path(NVBUF_TRANSFORM_INCLUDE_DIR
  NAMES nvbufsurftransform.h
  HINTS
    /usr/src/jetson_multimedia_api/include
    /usr/include/aarch64-linux-gnu/nvidia
)
find_path(CUDA_EGL_INCLUDE_DIR
  NAMES cudaEGL.h
  HINTS /usr/local/cuda/include
)
find_library(NVBUF_SURFACE_LIBRARY
  NAMES nvbufsurface
  HINTS /usr/lib/aarch64-linux-gnu/nvidia /usr/lib/aarch64-linux-gnu/tegra
)
find_library(NVBUF_TRANSFORM_LIBRARY
  NAMES nvbufsurftransform
  HINTS /usr/lib/aarch64-linux-gnu/nvidia /usr/lib/aarch64-linux-gnu/tegra
)
find_library(CUDA_RUNTIME_LIBRARY
  NAMES cudart
  HINTS /usr/local/cuda/lib64
)
find_library(CUDA_DRIVER_LIBRARY
  NAMES cuda
  HINTS
    /usr/lib/aarch64-linux-gnu
    /usr/lib/aarch64-linux-gnu/tegra
    /usr/local/cuda/lib64/stubs
)
find_library(EGL_LIBRARY
  NAMES EGL
  HINTS /usr/lib/aarch64-linux-gnu
)

set(CAMERA_DEV_HAS_V4L2_CUDA OFF)
if(JETSON_MULTIMEDIA_INCLUDE_DIR
   AND NVBUF_TRANSFORM_INCLUDE_DIR
   AND CUDA_EGL_INCLUDE_DIR
   AND NVBUF_SURFACE_LIBRARY
   AND NVBUF_TRANSFORM_LIBRARY
   AND CUDA_RUNTIME_LIBRARY
   AND CUDA_DRIVER_LIBRARY
   AND EGL_LIBRARY)
  set(CAMERA_DEV_HAS_V4L2_CUDA ON)
  message(STATUS "Jetson V4L2 DMABUF/CUDA backend enabled")
else()
  message(WARNING
    "Jetson Multimedia API/CUDA EGL dependencies not found; "
    "v4l2_cuda backend will report unavailable at runtime. "
    "NvBufSurface=${NVBUF_SURFACE_LIBRARY}, "
    "NvBufTransform=${NVBUF_TRANSFORM_LIBRARY}, "
    "CudaEGL=${CUDA_EGL_INCLUDE_DIR}, CudaDriver=${CUDA_DRIVER_LIBRARY}")
endif()
# file(GLOB OpenCV_LIBS "/usr/lib/aarch64-linux-gnu/libopencv_*.so.4.2")
# include_directories(/usr/include/opencv4)
message(STATUS "Found OpenCV libraries: ${OpenCV_LIBS}")
find_package(yaml_cpp_vendor REQUIRED)

# 头文件路径
include_directories(
  include
  ${OpenCV_INCLUDE_DIRS}
  ${GSTREAMER_INCLUDE_DIRS}
  ${CMAKE_CURRENT_BINARY_DIR}
)

add_library(camera_driver
  src/camera_driver.cpp
  src/v4l2_cuda_backend.cpp
)
target_include_directories(camera_driver PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
  ${GSTREAMER_INCLUDE_DIRS}
)
target_link_libraries(camera_driver
  ${OpenCV_LIBS}
  ${GSTREAMER_LIBRARIES}
)
if(CAMERA_DEV_HAS_V4L2_CUDA)
  target_compile_definitions(camera_driver PRIVATE CAMERA_DEV_HAS_V4L2_CUDA=1)
  target_include_directories(camera_driver PRIVATE
    ${JETSON_MULTIMEDIA_INCLUDE_DIR}
    ${NVBUF_TRANSFORM_INCLUDE_DIR}
    ${CUDA_EGL_INCLUDE_DIR}
  )
  target_link_libraries(camera_driver
    ${NVBUF_SURFACE_LIBRARY}
    ${NVBUF_TRANSFORM_LIBRARY}
    ${CUDA_RUNTIME_LIBRARY}
    ${CUDA_DRIVER_LIBRARY}
    ${EGL_LIBRARY}
  )
endif()

add_library(image_rectifier
  src/image_rectifier.cpp
)
target_include_directories(image_rectifier PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(image_rectifier
  ${OpenCV_LIBS}
)

add_library(camera_manager
  src/camera_config_loader.cpp
  src/camera_manager.cpp
)
target_include_directories(camera_manager PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(camera_manager
  PUBLIC
  camera_driver
  image_rectifier
  PRIVATE
  yaml-cpp
)

# 创建可执行节点（独立节点，非组件化）
add_executable(camera_dev_node
  src/main.cpp
  src/camera_node.cpp
)

ament_target_dependencies(camera_dev_node
  rclcpp
  sensor_msgs
  # tf2_eigen
  image_transport
  cv_bridge
  ament_index_cpp
  rosidl_default_runtime)

# 链接依赖库（优先使用CMake自动找到的4.5.2库）
target_link_libraries(camera_dev_node
  camera_manager
  ${ament_LIBRARIES}
)

install(TARGETS
  camera_driver
  image_rectifier
  camera_manager
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
)
install(TARGETS camera_dev_node
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

# 生成包配置
ament_export_include_directories(include)
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(rclcpp sensor_msgs cv_bridge ament_index_cpp yaml_cpp_vendor)
ament_package()
