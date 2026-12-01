#include "camera_dev/v4l2_cuda_backend.h"

#include <utility>

#ifndef CAMERA_DEV_HAS_V4L2_CUDA

namespace camera_dev
{

struct V4l2CudaBackend::Impl
{
  CameraConfig camera_config;
  RectifierConfig rectifier_config;
};

V4l2CudaBackend::V4l2CudaBackend(
  CameraConfig camera_config,
  RectifierConfig rectifier_config)
: impl_(std::make_unique<Impl>(
    Impl{std::move(camera_config), std::move(rectifier_config)}))
{
}

V4l2CudaBackend::~V4l2CudaBackend() = default;

bool V4l2CudaBackend::open(std::string * error_message)
{
  if (error_message != nullptr) {
    *error_message =
      "v4l2_cuda backend was requested, but Jetson Multimedia API/CUDA "
      "support was not found at build time";
  }
  return false;
}

void V4l2CudaBackend::close()
{
}

bool V4l2CudaBackend::pull(CameraFrame &, std::string * error_message)
{
  if (error_message != nullptr) {
    *error_message = "v4l2_cuda backend is unavailable in this build";
  }
  return false;
}

bool V4l2CudaBackend::isOpen() const
{
  return false;
}

}  // namespace camera_dev

#else

#include <cuda.h>
#include <cudaEGL.h>
#include <EGL/egl.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <NvBufSurface.h>
#include <nvbufsurftransform.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <sstream>

namespace camera_dev
{
namespace
{

constexpr unsigned int kBufferCount = 4;

std::string ErrnoMessage(const std::string & operation)
{
  std::ostringstream message;
  message << operation << ": " << std::strerror(errno) << " (" << errno << ")";
  return message.str();
}

unsigned int ToV4l2PixelFormat(const std::string & format)
{
  if (format == "YUYV") {
    return V4L2_PIX_FMT_YUYV;
  }
  if (format == "YVYU") {
    return V4L2_PIX_FMT_YVYU;
  }
  if (format == "VYUY") {
    return V4L2_PIX_FMT_VYUY;
  }
  return V4L2_PIX_FMT_UYVY;
}

NvBufSurfaceColorFormat ToNvColorFormat(unsigned int format)
{
  switch (format) {
    case V4L2_PIX_FMT_YUYV:
      return NVBUF_COLOR_FORMAT_YUYV;
    case V4L2_PIX_FMT_YVYU:
      return NVBUF_COLOR_FORMAT_YVYU;
    case V4L2_PIX_FMT_VYUY:
      return NVBUF_COLOR_FORMAT_VYUY;
    case V4L2_PIX_FMT_UYVY:
      return NVBUF_COLOR_FORMAT_UYVY;
    default:
      return NVBUF_COLOR_FORMAT_INVALID;
  }
}

}  // namespace

struct V4l2CudaBackend::Impl
{
  CameraConfig camera_config;
  RectifierConfig rectifier_config;
  int camera_fd = -1;
  unsigned int pixel_format = V4L2_PIX_FMT_UYVY;
  bool streaming = false;
  uint64_t sequence = 0;
  int conversion_rate_accumulator = 0;

  std::array<int, kBufferCount> capture_fds{{-1, -1, -1, -1}};
  std::array<NvBufSurface *, kBufferCount> capture_surfaces{{nullptr, nullptr, nullptr, nullptr}};
  std::array<bool, kBufferCount> capture_mapped{{false, false, false, false}};
  int rgba_fd = -1;
  NvBufSurface * rgba_surface = nullptr;
  bool rgba_egl_mapped = false;
  EGLDisplay egl_display = EGL_NO_DISPLAY;
  CUgraphicsResource cuda_resource = nullptr;

  cv::cuda::GpuMat rgba_gpu;
  cv::cuda::GpuMat rectified_rgba_gpu;
  cv::cuda::GpuMat bgr_gpu;
  cv::cuda::GpuMat map1_gpu;
  cv::cuda::GpuMat map2_gpu;
  cv::cuda::Stream cuda_stream;

  bool fail(std::string * destination, const std::string & message)
  {
    if (destination != nullptr) {
      *destination = message;
    }
    return false;
  }

  void release()
  {
    if (streaming && camera_fd >= 0) {
      v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      ioctl(camera_fd, VIDIOC_STREAMOFF, &type);
      streaming = false;
    }

    rgba_gpu.release();
    rectified_rgba_gpu.release();
    bgr_gpu.release();
    map1_gpu.release();
    map2_gpu.release();

    if (cuda_resource != nullptr) {
      cuGraphicsUnregisterResource(cuda_resource);
      cuda_resource = nullptr;
    }
    if (rgba_egl_mapped && rgba_surface != nullptr) {
      NvBufSurfaceUnMapEglImage(rgba_surface, 0);
      rgba_egl_mapped = false;
    }
    if (egl_display != EGL_NO_DISPLAY) {
      eglTerminate(egl_display);
      egl_display = EGL_NO_DISPLAY;
    }

    if (rgba_surface != nullptr) {
      NvBufSurfaceDestroy(rgba_surface);
      rgba_surface = nullptr;
    }
    rgba_fd = -1;
    for (unsigned int index = 0; index < kBufferCount; ++index) {
      if (capture_surfaces[index] != nullptr) {
        if (capture_mapped[index]) {
          NvBufSurfaceUnMap(capture_surfaces[index], 0, 0);
        }
        NvBufSurfaceDestroy(capture_surfaces[index]);
        capture_surfaces[index] = nullptr;
      }
      capture_mapped[index] = false;
      capture_fds[index] = -1;
    }
    if (camera_fd >= 0) {
      ::close(camera_fd);
      camera_fd = -1;
    }
  }

  bool configureCamera(std::string * error_message)
  {
    const std::string device = "/dev/video" + std::to_string(camera_config.device_id);
    camera_fd = ::open(device.c_str(), O_RDWR | O_NONBLOCK);
    if (camera_fd < 0) {
      return fail(error_message, ErrnoMessage("failed to open " + device));
    }

    pixel_format = ToV4l2PixelFormat(camera_config.input_format);
    if (ToNvColorFormat(pixel_format) == NVBUF_COLOR_FORMAT_INVALID) {
      return fail(error_message, "unsupported V4L2 CUDA input format");
    }

    v4l2_format format {};
    format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    format.fmt.pix.width = camera_config.width;
    format.fmt.pix.height = camera_config.height;
    format.fmt.pix.pixelformat = pixel_format;
    format.fmt.pix.field = V4L2_FIELD_INTERLACED;
    if (ioctl(camera_fd, VIDIOC_S_FMT, &format) < 0) {
      return fail(error_message, ErrnoMessage("VIDIOC_S_FMT failed"));
    }
    if (
      format.fmt.pix.width != static_cast<unsigned int>(camera_config.width) ||
      format.fmt.pix.height != static_cast<unsigned int>(camera_config.height) ||
      format.fmt.pix.pixelformat != pixel_format)
    {
      return fail(error_message, "camera did not accept the requested size/pixel format");
    }

    v4l2_streamparm stream_parameters {};
    stream_parameters.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    stream_parameters.parm.capture.timeperframe.numerator = 1;
    stream_parameters.parm.capture.timeperframe.denominator =
      static_cast<unsigned int>(camera_config.source_fps);
    ioctl(camera_fd, VIDIOC_S_PARM, &stream_parameters);
    return true;
  }

  bool allocateSurfaces(std::string * error_message)
  {
    NvBufSurfaceCreateParams capture_parameters {};
    capture_parameters.memType = NVBUF_MEM_SURFACE_ARRAY;
    capture_parameters.width = camera_config.width;
    capture_parameters.height = camera_config.height;
    capture_parameters.layout = NVBUF_LAYOUT_PITCH;
    capture_parameters.colorFormat = ToNvColorFormat(pixel_format);
    capture_parameters.gpuId = 0;
    for (unsigned int index = 0; index < kBufferCount; ++index) {
      if (NvBufSurfaceCreate(
          &capture_surfaces[index], 1, &capture_parameters) != 0)
      {
        return fail(error_message, "failed to allocate camera DMABUF surface");
      }
      // NvBufSurfaceCreate allocates batch capacity but leaves numFilled at
      // zero. Map/sync/transform operations reject index 0 until the single
      // surface in this batch is marked as valid.
      capture_surfaces[index]->numFilled = 1;
      capture_fds[index] =
        static_cast<int>(capture_surfaces[index]->surfaceList[0].bufferDesc);
    }

    NvBufSurfaceCreateParams rgba_parameters {};
    rgba_parameters.memType = NVBUF_MEM_SURFACE_ARRAY;
    rgba_parameters.width = camera_config.output_width;
    rgba_parameters.height = camera_config.output_height;
    rgba_parameters.layout = NVBUF_LAYOUT_PITCH;
    rgba_parameters.colorFormat = NVBUF_COLOR_FORMAT_RGBA;
    rgba_parameters.gpuId = 0;
    if (NvBufSurfaceCreate(&rgba_surface, 1, &rgba_parameters) != 0) {
      return fail(error_message, "failed to allocate VIC RGBA output surface");
    }
    rgba_surface->numFilled = 1;
    rgba_fd = static_cast<int>(rgba_surface->surfaceList[0].bufferDesc);
    return true;
  }

  bool queueCaptureBuffers(std::string * error_message)
  {
    v4l2_requestbuffers request {};
    request.count = kBufferCount;
    request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    request.memory = V4L2_MEMORY_DMABUF;
    if (ioctl(camera_fd, VIDIOC_REQBUFS, &request) < 0) {
      return fail(error_message, ErrnoMessage("VIDIOC_REQBUFS failed"));
    }
    if (request.count != kBufferCount) {
      return fail(error_message, "V4L2 returned fewer DMABUF slots than requested");
    }

    for (unsigned int index = 0; index < kBufferCount; ++index) {
      if (NvBufSurfaceMap(
          capture_surfaces[index], 0, 0, NVBUF_MAP_READ_WRITE) < 0)
      {
        return fail(error_message, "failed to map camera NvBufSurface");
      }
      capture_mapped[index] = true;

      v4l2_buffer buffer {};
      buffer.index = index;
      buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buffer.memory = V4L2_MEMORY_DMABUF;
      if (ioctl(camera_fd, VIDIOC_QUERYBUF, &buffer) < 0) {
        return fail(error_message, ErrnoMessage("VIDIOC_QUERYBUF failed"));
      }
      // VIDIOC_QUERYBUF may write the v4l2_buffer.m union. Always assign the
      // imported DMABUF fd immediately before VIDIOC_QBUF.
      buffer.m.fd = capture_fds[index];
      if (ioctl(camera_fd, VIDIOC_QBUF, &buffer) < 0) {
        return fail(error_message, ErrnoMessage("VIDIOC_QBUF failed"));
      }
    }
    return true;
  }

  bool prepareCuda(std::string * error_message)
  {
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0) {
      return fail(error_message, "OpenCV did not find a CUDA-enabled device");
    }
    cv::cuda::setDevice(0);
    egl_display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (egl_display == EGL_NO_DISPLAY ||
      !eglInitialize(egl_display, nullptr, nullptr))
    {
      return fail(error_message, "failed to initialize EGL display");
    }
    if (NvBufSurfaceMapEglImage(rgba_surface, 0) < 0) {
      return fail(error_message, "failed to map RGBA DMABUF as EGLImage");
    }
    rgba_egl_mapped = true;

    EGLImageKHR egl_image = rgba_surface->surfaceList[0].mappedAddr.eglImage;
    CUresult cuda_result = cuGraphicsEGLRegisterImage(
      &cuda_resource, egl_image, CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY);
    if (cuda_result != CUDA_SUCCESS) {
      const char * error_text = nullptr;
      cuGetErrorString(cuda_result, &error_text);
      return fail(
        error_message,
        std::string("cuGraphicsEGLRegisterImage failed: ") +
        (error_text != nullptr ? error_text : "unknown CUDA driver error"));
    }

    CUeglFrame egl_frame {};
    cuda_result = cuGraphicsResourceGetMappedEglFrame(
      &egl_frame, cuda_resource, 0, 0);
    if (cuda_result != CUDA_SUCCESS ||
      egl_frame.frameType != CU_EGL_FRAME_TYPE_PITCH)
    {
      return fail(error_message, "failed to get pitch CUDA frame from EGLImage");
    }

    rgba_gpu = cv::cuda::GpuMat(
      camera_config.output_height,
      camera_config.output_width,
      CV_8UC4,
      egl_frame.frame.pPitch[0],
      egl_frame.pitch);

    const double scale_x =
      static_cast<double>(rectifier_config.target_width) /
      static_cast<double>(rectifier_config.source_width);
    const double scale_y =
      static_cast<double>(rectifier_config.target_height) /
      static_cast<double>(rectifier_config.source_height);
    cv::Mat camera_matrix = cv::Mat::eye(3, 3, CV_64F);
    camera_matrix.at<double>(0, 0) = rectifier_config.fx * scale_x;
    camera_matrix.at<double>(0, 2) = rectifier_config.cx * scale_x;
    camera_matrix.at<double>(1, 1) = rectifier_config.fy * scale_y;
    camera_matrix.at<double>(1, 2) = rectifier_config.cy * scale_y;
    cv::Mat distortion = (
      cv::Mat_<double>(5, 1) <<
        rectifier_config.k1,
        rectifier_config.k2,
        rectifier_config.p1,
        rectifier_config.p2,
        rectifier_config.k3);
    cv::Mat map1;
    cv::Mat map2;
    cv::initUndistortRectifyMap(
      camera_matrix,
      distortion,
      cv::Mat(),
      camera_matrix,
      cv::Size(rectifier_config.target_width, rectifier_config.target_height),
      CV_32FC1,
      map1,
      map2);
    map1_gpu.upload(map1, cuda_stream);
    map2_gpu.upload(map2, cuda_stream);
    cuda_stream.waitForCompletion();
    return true;
  }

  bool start(std::string * error_message)
  {
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (ioctl(camera_fd, VIDIOC_STREAMON, &type) < 0) {
      return fail(error_message, ErrnoMessage("VIDIOC_STREAMON failed"));
    }
    streaming = true;
    return true;
  }

};

V4l2CudaBackend::V4l2CudaBackend(
  CameraConfig camera_config,
  RectifierConfig rectifier_config)
: impl_(std::make_unique<Impl>())
{
  impl_->camera_config = std::move(camera_config);
  impl_->rectifier_config = std::move(rectifier_config);
}

V4l2CudaBackend::~V4l2CudaBackend()
{
  close();
}

bool V4l2CudaBackend::open(std::string * error_message)
{
  if (isOpen()) {
    return true;
  }
  if (
    !impl_->configureCamera(error_message) ||
    !impl_->allocateSurfaces(error_message) ||
    !impl_->queueCaptureBuffers(error_message) ||
    !impl_->prepareCuda(error_message) ||
    !impl_->start(error_message))
  {
    impl_->release();
    return false;
  }
  return true;
}

void V4l2CudaBackend::close()
{
  impl_->release();
}

bool V4l2CudaBackend::pull(CameraFrame & frame, std::string * error_message)
{
  if (!isOpen()) {
    return impl_->fail(error_message, "V4L2 CUDA camera is not open");
  }

  pollfd descriptor {};
  descriptor.fd = impl_->camera_fd;
  descriptor.events = POLLIN;
  const int poll_result = poll(
    &descriptor, 1, std::max(1, impl_->camera_config.pull_timeout_ms));
  if (poll_result <= 0) {
    if (poll_result < 0 && errno != EINTR) {
      return impl_->fail(error_message, ErrnoMessage("camera poll failed"));
    }
    return impl_->fail(error_message, "camera frame timeout");
  }

  v4l2_buffer buffer {};
  buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  buffer.memory = V4L2_MEMORY_DMABUF;
  if (ioctl(impl_->camera_fd, VIDIOC_DQBUF, &buffer) < 0) {
    return impl_->fail(error_message, ErrnoMessage("VIDIOC_DQBUF failed"));
  }

  const int source_fps = std::max(1, impl_->camera_config.source_fps);
  const int convert_fps = std::max(
    1, std::min(impl_->camera_config.convert_fps, source_fps));
  impl_->conversion_rate_accumulator += convert_fps;
  if (impl_->conversion_rate_accumulator < source_fps) {
    if (buffer.index >= kBufferCount) {
      return impl_->fail(error_message, "V4L2 returned an invalid buffer index");
    }
    buffer.m.fd = impl_->capture_fds[buffer.index];
    if (ioctl(impl_->camera_fd, VIDIOC_QBUF, &buffer) < 0) {
      return impl_->fail(error_message, ErrnoMessage("VIDIOC_QBUF failed"));
    }
    // Keep draining the 30 Hz capture queue, but only send the configured
    // convert_fps frames through VIC/CUDA.
    return pull(frame, error_message);
  }
  impl_->conversion_rate_accumulator -= source_fps;

  bool success = false;
  do {
    if (buffer.index >= kBufferCount) {
      impl_->fail(error_message, "V4L2 returned an invalid buffer index");
      break;
    }
    NvBufSurface * capture_surface = impl_->capture_surfaces[buffer.index];
    if (NvBufSurfaceSyncForDevice(capture_surface, 0, 0) < 0) {
      impl_->fail(error_message, "failed to synchronize capture surface for VIC");
      break;
    }

    NvBufSurfTransformRect source_rect {
      0,
      0,
      static_cast<unsigned int>(impl_->camera_config.width),
      static_cast<unsigned int>(impl_->camera_config.height)};
    NvBufSurfTransformRect destination_rect {
      0,
      0,
      static_cast<unsigned int>(impl_->camera_config.output_width),
      static_cast<unsigned int>(impl_->camera_config.output_height)};
    NvBufSurfTransformParams transform {};
    transform.src_rect = &source_rect;
    transform.dst_rect = &destination_rect;
    transform.transform_flag = static_cast<NvBufSurfTransform_Transform_Flag>(
      NVBUFSURF_TRANSFORM_FILTER |
      NVBUFSURF_TRANSFORM_CROP_SRC |
      NVBUFSURF_TRANSFORM_CROP_DST);
    transform.transform_flip = NvBufSurfTransform_None;
    transform.transform_filter = NvBufSurfTransformInter_Algo3;
    if (NvBufSurfTransform(
        capture_surface, impl_->rgba_surface, &transform) != 0)
    {
      impl_->fail(error_message, "VIC UYVY-to-RGBA transform failed");
      break;
    }

    try {
      cv::cuda::remap(
        impl_->rgba_gpu,
        impl_->rectified_rgba_gpu,
        impl_->map1_gpu,
        impl_->map2_gpu,
        cv::INTER_LINEAR,
        cv::BORDER_CONSTANT,
        cv::Scalar(),
        impl_->cuda_stream);
      cv::cuda::cvtColor(
        impl_->rectified_rgba_gpu,
        impl_->bgr_gpu,
        cv::COLOR_RGBA2BGR,
        0,
        impl_->cuda_stream);
      impl_->bgr_gpu.download(frame.image, impl_->cuda_stream);
      impl_->cuda_stream.waitForCompletion();
    } catch (const cv::Exception & exception) {
      impl_->fail(
        error_message,
        std::string("CUDA rectify/download failed: ") + exception.what());
      break;
    }

    frame.device_id = impl_->camera_config.device_id;
    frame.seq = ++impl_->sequence;
    frame.rectified = true;
    frame.steady_stamp = std::chrono::steady_clock::now();
    frame.system_stamp = std::chrono::system_clock::now();
    success = true;
  } while (false);

  if (buffer.index >= kBufferCount) {
    return impl_->fail(error_message, "cannot requeue invalid V4L2 buffer index");
  }
  buffer.m.fd = impl_->capture_fds[buffer.index];
  if (ioctl(impl_->camera_fd, VIDIOC_QBUF, &buffer) < 0) {
    return impl_->fail(error_message, ErrnoMessage("VIDIOC_QBUF failed"));
  }
  return success;
}

bool V4l2CudaBackend::isOpen() const
{
  return impl_->camera_fd >= 0 && impl_->streaming;
}

}  // namespace camera_dev

#endif
