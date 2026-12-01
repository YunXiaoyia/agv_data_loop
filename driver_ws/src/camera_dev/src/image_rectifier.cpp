#include "camera_dev/image_rectifier.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>

namespace camera_dev
{

ImageRectifier::ImageRectifier(const RectifierConfig & config)
{
  configure(config);
}

void ImageRectifier::configure(const RectifierConfig & config)
{
  config_ = config;
  if (config_.target_width <= 0) {
    config_.target_width = config_.source_width;
  }
  if (config_.target_height <= 0) {
    config_.target_height = config_.source_height;
  }

  const double scale_x = static_cast<double>(config_.target_width) /
    static_cast<double>(config_.source_width);
  const double scale_y = static_cast<double>(config_.target_height) /
    static_cast<double>(config_.source_height);

  camera_matrix_ = cv::Mat::eye(3, 3, CV_64F);
  camera_matrix_.at<double>(0, 0) = config_.fx * scale_x;
  camera_matrix_.at<double>(0, 2) = config_.cx * scale_x;
  camera_matrix_.at<double>(1, 1) = config_.fy * scale_y;
  camera_matrix_.at<double>(1, 2) = config_.cy * scale_y;

  distortion_coeffs_ = cv::Mat::zeros(5, 1, CV_64F);
  distortion_coeffs_.at<double>(0, 0) = config_.k1;
  distortion_coeffs_.at<double>(1, 0) = config_.k2;
  distortion_coeffs_.at<double>(2, 0) = config_.p1;
  distortion_coeffs_.at<double>(3, 0) = config_.p2;
  distortion_coeffs_.at<double>(4, 0) = config_.k3;

  const cv::Size image_size(config_.target_width, config_.target_height);
  // Use CV_32FC1 so the same maps work for both CPU and CUDA remap.
  cv::initUndistortRectifyMap(
    camera_matrix_,
    distortion_coeffs_,
    cv::Mat(),
    camera_matrix_,
    image_size,
    CV_32FC1,
    rectification_map1_,
    rectification_map2_);

  gpu_available_ = false;
  if (config_.use_gpu) {
    try {
      if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
        d_map1_.upload(rectification_map1_);
        d_map2_.upload(rectification_map2_);
        gpu_available_ = true;
        std::cout << "[image_rectifier] GPU remap enabled (device count: "
                  << cv::cuda::getCudaEnabledDeviceCount() << ")" << std::endl;
      } else {
        std::cerr << "[image_rectifier] No CUDA device found, falling back to CPU remap"
                  << std::endl;
      }
    } catch (const cv::Exception & e) {
      std::cerr << "[image_rectifier] Failed to upload remap maps to GPU: "
                << e.what() << ", falling back to CPU remap" << std::endl;
    }
  } else {
    std::cout << "[image_rectifier] GPU remap disabled by config, using CPU remap"
              << std::endl;
  }

  configured_ = true;
}

bool ImageRectifier::isConfigured() const
{
  return configured_;
}

bool ImageRectifier::rectify(const cv::Mat & input, cv::Mat & output) const
{
  if (!configured_ || input.empty()) {
    return false;
  }

  const cv::Size target_size = targetSize();
  cv::Mat source;
  if (input.size() != target_size) {
    cv::resize(input, source, target_size);
  } else {
    source = input;
  }

  if (gpu_available_) {
    try {
      d_input_.upload(source);
      cv::cuda::remap(d_input_, d_output_, d_map1_, d_map2_, cv::INTER_LINEAR);
      d_output_.download(output);
      return true;
    } catch (const cv::Exception & e) {
      std::cerr << "[image_rectifier] GPU remap failed: " << e.what()
                << ", falling back to CPU remap" << std::endl;
      // Fall through to CPU path.
    }
  }

  cv::remap(source, output, rectification_map1_, rectification_map2_, cv::INTER_LINEAR);
  return true;
}

const RectifierConfig & ImageRectifier::config() const
{
  return config_;
}

const cv::Mat & ImageRectifier::cameraMatrix() const
{
  return camera_matrix_;
}

const cv::Mat & ImageRectifier::distortionCoeffs() const
{
  return distortion_coeffs_;
}

cv::Size ImageRectifier::targetSize() const
{
  return cv::Size(config_.target_width, config_.target_height);
}

}  // namespace camera_dev
