#ifndef CAMERA_DEV__V4L2_CUDA_BACKEND_H_
#define CAMERA_DEV__V4L2_CUDA_BACKEND_H_

#include "camera_dev/camera_driver.h"
#include "camera_dev/image_rectifier.h"

#include <memory>
#include <string>

namespace camera_dev
{

// Jetson-only capture path:
// V4L2 DMABUF -> VIC RGBA -> CUDA remap/color conversion -> one CPU download.
class V4l2CudaBackend
{
public:
  V4l2CudaBackend(CameraConfig camera_config, RectifierConfig rectifier_config);
  ~V4l2CudaBackend();

  V4l2CudaBackend(const V4l2CudaBackend &) = delete;
  V4l2CudaBackend & operator=(const V4l2CudaBackend &) = delete;

  bool open(std::string * error_message);
  void close();
  bool pull(CameraFrame & frame, std::string * error_message);
  bool isOpen() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace camera_dev

#endif  // CAMERA_DEV__V4L2_CUDA_BACKEND_H_
