#ifndef CAMERA_DEV__IMAGE_RECTIFIER_H_
#define CAMERA_DEV__IMAGE_RECTIFIER_H_

#include <opencv2/core.hpp>
#include <opencv2/cudawarping.hpp>

namespace camera_dev
{

struct RectifierConfig
{
  int source_width = 1920;
  int source_height = 1080;
  int target_width = 1920;
  int target_height = 1080;

  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;
  bool use_gpu = true;
};

class ImageRectifier
{
public:
  ImageRectifier() = default;
  explicit ImageRectifier(const RectifierConfig & config);

  void configure(const RectifierConfig & config);
  bool isConfigured() const;

  bool rectify(const cv::Mat & input, cv::Mat & output) const;

  const RectifierConfig & config() const;
  const cv::Mat & cameraMatrix() const;
  const cv::Mat & distortionCoeffs() const;
  cv::Size targetSize() const;

private:
  RectifierConfig config_;
  bool configured_ = false;
  bool gpu_available_ = false;
  cv::Mat camera_matrix_;
  cv::Mat distortion_coeffs_;
  cv::Mat rectification_map1_;
  cv::Mat rectification_map2_;

  // GPU remap maps and reusable buffers
  cv::cuda::GpuMat d_map1_;
  cv::cuda::GpuMat d_map2_;
  mutable cv::cuda::GpuMat d_input_;
  mutable cv::cuda::GpuMat d_output_;
};

}  // namespace camera_dev

#endif  // CAMERA_DEV__IMAGE_RECTIFIER_H_
