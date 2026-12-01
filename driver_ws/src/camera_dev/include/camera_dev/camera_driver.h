#ifndef CAMERA_DEV__CAMERA_DRIVER_H_
#define CAMERA_DEV__CAMERA_DRIVER_H_

#include <opencv2/core.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace camera_dev
{

struct RectifierConfig;
class V4l2CudaBackend;

struct CameraConfig
{
  int device_id = 0;
  int width = 1920;
  int height = 1080;
  int output_width = 1920;
  int output_height = 1080;
  int source_fps = 30;
  int convert_fps = 10;
  int pull_timeout_ms = 500;
  bool drop_before_convert = true;
  std::string input_format = "UYVY";
  std::string backend = "gstreamer";
};

struct CameraFrame
{
  int device_id = 0;
  uint64_t seq = 0;
  cv::Mat image;
  bool rectified = false;
  std::chrono::steady_clock::time_point steady_stamp;
  std::chrono::system_clock::time_point system_stamp;
};

class CameraDriver
{
public:
  explicit CameraDriver(CameraConfig config);
  CameraDriver(CameraConfig config, const RectifierConfig & rectifier_config);
  ~CameraDriver();

  CameraDriver(const CameraDriver &) = delete;
  CameraDriver & operator=(const CameraDriver &) = delete;

  bool start(std::string * error_message = nullptr);
  void stop();

  bool isRunning() const;
  bool isAlive() const;
  std::string lastError() const;
  const CameraConfig & config() const;

  bool readFrame(CameraFrame & frame);
  bool getLatestFrame(CameraFrame & frame) const;

private:
  void captureLoop();
  bool openDevice(std::string * error_message);
  void closeDevice();
  bool pullFrame(CameraFrame & frame);
  bool pollPipelineError(std::string * error_message);
  std::string buildPipeline() const;
  void markFailure();
  void setLastError(const std::string & error_message);
  void clearLastError();

  CameraConfig config_;
  std::atomic<bool> running_{false};
  std::atomic<bool> alive_{false};
  std::thread capture_thread_;

  mutable std::mutex frame_mutex_;
  CameraFrame latest_frame_;
  uint64_t latest_frame_seq_{0};

  mutable std::mutex device_mutex_;
  void * gst_pipeline_{nullptr};
  void * gst_appsink_{nullptr};
  cv::Mat frame_buffer_;
  std::unique_ptr<V4l2CudaBackend> v4l2_cuda_backend_;

  mutable std::mutex error_mutex_;
  std::string last_error_;
};

class MultiCameraDriver
{
public:
  explicit MultiCameraDriver(std::vector<CameraConfig> configs);
  ~MultiCameraDriver();

  MultiCameraDriver(const MultiCameraDriver &) = delete;
  MultiCameraDriver & operator=(const MultiCameraDriver &) = delete;

  bool startAll(std::vector<std::string> * error_messages = nullptr);
  void stopAll();

  size_t cameraCount() const;
  CameraDriver * camera(size_t index);
  const CameraDriver * camera(size_t index) const;
  bool getLatestFrame(size_t index, CameraFrame & frame) const;

private:
  std::vector<std::unique_ptr<CameraDriver>> cameras_;
};

}  // namespace camera_dev

#endif  // CAMERA_DEV__CAMERA_DRIVER_H_
