#include "camera_dev/camera_driver.h"
#include "camera_dev/image_rectifier.h"
#include "camera_dev/v4l2_cuda_backend.h"

#include <gst/app/gstappsink.h>
#include <gst/base/gstbasesink.h>
#include <gst/gst.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <sstream>
#include <utility>

/*
目前链路：
videorate -> 10Hz UYVY
-> nvvidconv
-> video/x-raw, width=<target_width>, height=<target_height>, format=BGRx
-> videoconvert
-> video/x-raw, format=BGR
-> appsink
*/



namespace camera_dev
{
namespace
{

void InitGstOnce()
{
  static const bool initialized = []() {
    gst_init(nullptr, nullptr);
    return true;
  }();
  (void)initialized;
}

}  // namespace

CameraDriver::CameraDriver(CameraConfig config)
: config_(std::move(config))
{
}

CameraDriver::CameraDriver(
  CameraConfig config,
  const RectifierConfig & rectifier_config)
: config_(std::move(config))
{
  if (config_.backend == "v4l2_cuda") {
    v4l2_cuda_backend_ =
      std::make_unique<V4l2CudaBackend>(config_, rectifier_config);
  }
}

CameraDriver::~CameraDriver()
{
  stop();
}

bool CameraDriver::start(std::string * error_message)
{
  if (running_.load()) {
    return true;
  }

  if (!openDevice(error_message)) {
    return false;
  }

  running_.store(true);
  capture_thread_ = std::thread(&CameraDriver::captureLoop, this);
  return true;
}

void CameraDriver::stop()
{
  if (running_.exchange(false)) {
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }
  }
  closeDevice();
}

bool CameraDriver::isRunning() const
{
  return running_.load();
}

bool CameraDriver::isAlive() const
{
  return alive_.load();
}

std::string CameraDriver::lastError() const
{
  std::lock_guard<std::mutex> lock(error_mutex_);
  return last_error_;
}

const CameraConfig & CameraDriver::config() const
{
  return config_;
}

bool CameraDriver::readFrame(CameraFrame & frame)
{
  if (running_.load()) {
    return getLatestFrame(frame);
  }

  std::string error_message;
  const bool device_closed = v4l2_cuda_backend_ != nullptr ?
    !v4l2_cuda_backend_->isOpen() : gst_pipeline_ == nullptr;
  if (device_closed && !openDevice(&error_message)) {
    return false;
  }

  return pullFrame(frame);
}

bool CameraDriver::getLatestFrame(CameraFrame & frame) const
{
  std::lock_guard<std::mutex> lock(frame_mutex_);
  if (latest_frame_.image.empty()) {
    return false;
  }
  frame = latest_frame_;
  return true;
}

void CameraDriver::captureLoop()
{
  while (running_.load()) {
    CameraFrame frame;
    if (pullFrame(frame)) {
      alive_.store(true);
      clearLastError();

      CameraFrame stored_frame = frame;
      if (v4l2_cuda_backend_ != nullptr) {
        stored_frame.image = std::move(frame.image);
      } else {
        stored_frame.image = frame.image.clone();
      }
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        latest_frame_ = std::move(stored_frame);
      }
      continue;
    }

    markFailure();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

bool CameraDriver::openDevice(std::string * error_message)
{
  if (v4l2_cuda_backend_ != nullptr) {
    clearLastError();
    if (!v4l2_cuda_backend_->open(error_message)) {
      setLastError(
        error_message != nullptr ? *error_message : "failed to open V4L2 CUDA backend");
      alive_.store(false);
      return false;
    }
    alive_.store(true);
    return true;
  }

  InitGstOnce();
  clearLastError();

  std::lock_guard<std::mutex> lock(device_mutex_);
  if (gst_pipeline_ != nullptr && gst_appsink_ != nullptr) {
    return true;
  }

  const std::string pipeline = buildPipeline();
  std::cout << "[camera_driver] Opening camera pipeline: " << pipeline << std::endl;
  GError * error = nullptr;
  GstElement * pipeline_element = gst_parse_launch(pipeline.c_str(), &error);
  if (error != nullptr) {
    if (error_message != nullptr) {
      *error_message = error->message;
    }
    setLastError(error->message);
    g_error_free(error);
    return false;
  }

  if (pipeline_element == nullptr) {
    if (error_message != nullptr) {
      *error_message = "gst_parse_launch returned null pipeline";
    }
    setLastError("gst_parse_launch returned null pipeline");
    return false;
  }

  GstElement * appsink = gst_bin_get_by_name(GST_BIN(pipeline_element), "camera_sink");
  if (appsink == nullptr) {
    gst_object_unref(pipeline_element);
    if (error_message != nullptr) {
      *error_message = "failed to get appsink from pipeline";
    }
    setLastError("failed to get appsink from pipeline");
    return false;
  }

  gst_app_sink_set_drop(GST_APP_SINK(appsink), true);
  gst_app_sink_set_max_buffers(GST_APP_SINK(appsink), 1);
  gst_app_sink_set_emit_signals(GST_APP_SINK(appsink), false);
  gst_base_sink_set_sync(GST_BASE_SINK(appsink), false);

  const GstStateChangeReturn ret = gst_element_set_state(pipeline_element, GST_STATE_PLAYING);
  if (ret == GST_STATE_CHANGE_FAILURE) {
    gst_object_unref(appsink);
    gst_object_unref(pipeline_element);
    if (error_message != nullptr) {
      *error_message = "failed to set camera pipeline to PLAYING";
    }
    setLastError("failed to set camera pipeline to PLAYING");
    return false;
  }

  gst_pipeline_ = pipeline_element;
  gst_appsink_ = appsink;
  alive_.store(true);
  return true;
}

void CameraDriver::closeDevice()
{
  if (v4l2_cuda_backend_ != nullptr) {
    v4l2_cuda_backend_->close();
    alive_.store(false);
    std::lock_guard<std::mutex> frame_lock(frame_mutex_);
    latest_frame_ = CameraFrame{};
    return;
  }

  std::lock_guard<std::mutex> lock(device_mutex_);
  GstElement * pipeline = static_cast<GstElement *>(gst_pipeline_);
  GstElement * appsink = static_cast<GstElement *>(gst_appsink_);

  if (pipeline != nullptr) {
    gst_element_set_state(pipeline, GST_STATE_NULL);
  }
  if (appsink != nullptr) {
    gst_object_unref(appsink);
  }
  if (pipeline != nullptr) {
    gst_object_unref(pipeline);
  }

  gst_pipeline_ = nullptr;
  gst_appsink_ = nullptr;
  alive_.store(false);

  std::lock_guard<std::mutex> frame_lock(frame_mutex_);
  latest_frame_ = CameraFrame{};
}

bool CameraDriver::pullFrame(CameraFrame & frame)
{
  if (v4l2_cuda_backend_ != nullptr) {
    std::string error_message;
    if (!v4l2_cuda_backend_->pull(frame, &error_message)) {
      setLastError(error_message);
      return false;
    }
    return true;
  }

  GstElement * appsink = nullptr;
  {
    std::lock_guard<std::mutex> lock(device_mutex_);
    appsink = static_cast<GstElement *>(gst_appsink_);
    if (appsink == nullptr) {
      alive_.store(false);
      return false;
    }
    gst_object_ref(appsink);
  }

  GstSample * sample = gst_app_sink_try_pull_sample(
    GST_APP_SINK(appsink),
    static_cast<guint64>(std::max(1, config_.pull_timeout_ms)) * GST_MSECOND);
  gst_object_unref(appsink);

  if (sample == nullptr) {
    std::string pipeline_error;
    if (pollPipelineError(&pipeline_error)) {
      closeDevice();
    }
    return false;
  }

  GstBuffer * buffer = gst_sample_get_buffer(sample);
  GstCaps * caps = gst_sample_get_caps(sample);
  if (buffer == nullptr || caps == nullptr) {
    setLastError("camera sample missing buffer or caps");
    gst_sample_unref(sample);
    return false;
  }

  GstStructure * structure = gst_caps_get_structure(caps, 0);
  int width = 0;
  int height = 0;
  if (!gst_structure_get_int(structure, "width", &width) ||
    !gst_structure_get_int(structure, "height", &height))
  {
    setLastError("camera sample caps missing width or height");
    gst_sample_unref(sample);
    return false;
  }

  GstMapInfo map_info;
  if (!gst_buffer_map(buffer, &map_info, GST_MAP_READ)) {
    setLastError("failed to map camera buffer");
    gst_sample_unref(sample);
    return false;
  }

  constexpr int kChannels = 3;
  const size_t expected_size =
    static_cast<size_t>(width) * static_cast<size_t>(height) * kChannels;
  if (map_info.size < expected_size) {
    setLastError("camera buffer smaller than expected BGR image size");
    gst_buffer_unmap(buffer, &map_info);
    gst_sample_unref(sample);
    return false;
  }

  if (frame_buffer_.empty() || frame_buffer_.cols != width ||
    frame_buffer_.rows != height || frame_buffer_.type() != CV_8UC3)
  {
    frame_buffer_ = cv::Mat(height, width, CV_8UC3);
  }

  std::memcpy(frame_buffer_.data, map_info.data, expected_size);
  gst_buffer_unmap(buffer, &map_info);
  gst_sample_unref(sample);

  frame.device_id = config_.device_id;
  frame.seq = ++latest_frame_seq_;
  frame.steady_stamp = std::chrono::steady_clock::now();
  frame.system_stamp = std::chrono::system_clock::now();
  frame.image = frame_buffer_;
  return true;
}

bool CameraDriver::pollPipelineError(std::string * error_message)
{
  GstElement * pipeline = nullptr;
  {
    std::lock_guard<std::mutex> lock(device_mutex_);
    pipeline = static_cast<GstElement *>(gst_pipeline_);
    if (pipeline == nullptr) {
      return false;
    }
    gst_object_ref(pipeline);
  }

  GstBus * bus = gst_element_get_bus(pipeline);
  gst_object_unref(pipeline);
  if (bus == nullptr) {
    return false;
  }

  GstMessage * message = gst_bus_timed_pop_filtered(
    bus,
    0,
    static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
  gst_object_unref(bus);

  if (message == nullptr) {
    return false;
  }

  std::string parsed_message;
  if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
    GError * error = nullptr;
    gchar * debug = nullptr;
    gst_message_parse_error(message, &error, &debug);
    if (error != nullptr) {
      parsed_message = error->message;
      g_error_free(error);
    } else {
      parsed_message = "camera pipeline reported an unknown GStreamer error";
    }
    if (debug != nullptr) {
      parsed_message += " (";
      parsed_message += debug;
      parsed_message += ")";
      g_free(debug);
    }
  } else {
    parsed_message = "camera pipeline reached EOS";
  }
  gst_message_unref(message);

  setLastError(parsed_message);
  if (error_message != nullptr) {
    *error_message = parsed_message;
  }
  return true;
}

std::string CameraDriver::buildPipeline() const
{
  const int source_fps = std::max(1, config_.source_fps);
  const int convert_fps = std::max(1, std::min(config_.convert_fps, source_fps));

  std::ostringstream pipeline;
  pipeline << "v4l2src device=/dev/video" << config_.device_id << " io-mode=2 ! "
           << "video/x-raw, width=" << config_.width
           << ", height=" << config_.height
           << ", framerate=" << source_fps << "/1"
           << ", format=" << config_.input_format << " ! ";

  if (config_.drop_before_convert) {
    pipeline << "queue leaky=downstream max-size-buffers=2 ! ";
    if (convert_fps < source_fps) {
      pipeline << "videorate drop-only=true ! "
               << "video/x-raw, framerate=" << convert_fps << "/1 ! ";
    }
  } else {
    pipeline << "queue max-size-buffers=2 ! ";
  }

  pipeline << "nvvidconv ! "
           << "video/x-raw, width=" << config_.output_width
           << ", height=" << config_.output_height
           << ", format=BGRx ! "
           << "videoconvert ! "
           << "video/x-raw, format=BGR ! "
           << "appsink name=camera_sink drop=true max-buffers=1 sync=false emit-signals=false";
  return pipeline.str();
}

void CameraDriver::markFailure()
{
  alive_.store(false);
}

void CameraDriver::setLastError(const std::string & error_message)
{
  std::lock_guard<std::mutex> lock(error_mutex_);
  last_error_ = error_message;
}

void CameraDriver::clearLastError()
{
  std::lock_guard<std::mutex> lock(error_mutex_);
  last_error_.clear();
}

MultiCameraDriver::MultiCameraDriver(std::vector<CameraConfig> configs)
{
  cameras_.reserve(configs.size());
  for (auto & config : configs) {
    cameras_.push_back(std::make_unique<CameraDriver>(std::move(config)));
  }
}

MultiCameraDriver::~MultiCameraDriver()
{
  stopAll();
}

bool MultiCameraDriver::startAll(std::vector<std::string> * error_messages)
{
  bool all_started = true;
  if (error_messages != nullptr) {
    error_messages->clear();
    error_messages->reserve(cameras_.size());
  }

  for (auto & camera : cameras_) {
    std::string error_message;
    const bool started = camera->start(&error_message);
    all_started = all_started && started;
    if (error_messages != nullptr) {
      error_messages->push_back(error_message);
    }
  }

  return all_started;
}

void MultiCameraDriver::stopAll()
{
  for (auto & camera : cameras_) {
    camera->stop();
  }
}

size_t MultiCameraDriver::cameraCount() const
{
  return cameras_.size();
}

CameraDriver * MultiCameraDriver::camera(size_t index)
{
  if (index >= cameras_.size()) {
    return nullptr;
  }
  return cameras_[index].get();
}

const CameraDriver * MultiCameraDriver::camera(size_t index) const
{
  if (index >= cameras_.size()) {
    return nullptr;
  }
  return cameras_[index].get();
}

bool MultiCameraDriver::getLatestFrame(size_t index, CameraFrame & frame) const
{
  const CameraDriver * selected_camera = camera(index);
  if (selected_camera == nullptr) {
    return false;
  }
  return selected_camera->getLatestFrame(frame);
}

}  // namespace camera_dev
