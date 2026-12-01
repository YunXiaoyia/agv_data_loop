#include "camera_dev/camera_node.h"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cv_bridge/cv_bridge.h>
#include <std_msgs/msg/header.hpp>

#include <algorithm>
#include <chrono>
#include <functional>
#include <stdexcept>
#include <thread>

namespace camera_dev
{
namespace
{

constexpr auto kReconnectGracePeriod = std::chrono::seconds(3);

void FillCameraInfo(
  sensor_msgs::msg::CameraInfo & camera_info_msg,
  const ImageRectifier & rectifier,
  const CameraPipelineConfig & config)
{
  const RectifierConfig & rectifier_config = config.rectifier_config;
  const cv::Mat & scaled_camera_matrix = rectifier.cameraMatrix();

  camera_info_msg.header.frame_id = config.frame_id;
  camera_info_msg.height = static_cast<uint32_t>(rectifier_config.target_height);
  camera_info_msg.width = static_cast<uint32_t>(rectifier_config.target_width);
  camera_info_msg.distortion_model = "plumb_bob";
  camera_info_msg.d = {
    rectifier_config.k1,
    rectifier_config.k2,
    rectifier_config.p1,
    rectifier_config.p2,
    rectifier_config.k3};
  camera_info_msg.k = {
    scaled_camera_matrix.at<double>(0, 0), 0.0, scaled_camera_matrix.at<double>(0, 2),
    0.0, scaled_camera_matrix.at<double>(1, 1), scaled_camera_matrix.at<double>(1, 2),
    0.0, 0.0, 1.0};
  camera_info_msg.r = {
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0};
  camera_info_msg.p = {
    scaled_camera_matrix.at<double>(0, 0), 0.0, scaled_camera_matrix.at<double>(0, 2), 0.0,
    0.0, scaled_camera_matrix.at<double>(1, 1), scaled_camera_matrix.at<double>(1, 2), 0.0,
    0.0, 0.0, 1.0, 0.0};
}

}  // namespace

CameraNode::CameraNode(rclcpp::Node::SharedPtr node)
: node_(node),
  is_alive_(false),
  is_running_(false),
  algorithm_hz_(10)
{
  Init();
}

CameraNode::~CameraNode()
{
  StopQuery();
  if (camera_manager_) {
    camera_manager_->stop();
  }
}

void CameraNode::Init()
{
  std::string default_config_file;
  try {
    default_config_file = ament_index_cpp::get_package_share_directory("camera_dev") +
      "/config/camera_dev_params_3cam.yaml";
  } catch (const std::exception & e) {
    RCLCPP_WARN(
      node_->get_logger(),
      "Failed to get package share directory for camera_dev, fallback to relative config path: %s",
      e.what());
    default_config_file = "config/camera_dev_params_3cam.yaml";
  }

  node_->declare_parameter<std::string>("config_file", default_config_file);
  const std::string config_file = node_->get_parameter("config_file").as_string();
  RCLCPP_INFO(node_->get_logger(), "[Init] config yaml path: %s", config_file.c_str());

  camera_manager_ = std::make_unique<CameraManager>(config_file);
  const auto & configs = camera_manager_->configs();
  if (configs.empty()) {
    throw std::runtime_error("camera yaml produced no cameras");
  }
  
  rclcpp::QoS image_qos(rclcpp::KeepLast(1));
  image_qos.reliable();
  cameras_.reserve(configs.size());
  algorithm_hz_ = 1;

  for (const auto & config : configs) {
    auto camera = std::make_unique<CameraRuntime>();
    camera->name = config.name;
    camera->frame_id = config.frame_id;
    camera->camera_id = config.driver_config.device_id;
    camera->algorithm_hz = config.algorithm_hz;
    camera->debug_mode = config.debug_mode;
    const auto now = std::chrono::steady_clock::now();
    camera->last_success_time = now;
    camera->reconnect_grace_until = now + kReconnectGracePeriod;

    const ImageRectifier * rectifier = camera_manager_->rectifier(camera->camera_id);
    if (rectifier == nullptr) {
      throw std::runtime_error("camera rectifier missing for id " + std::to_string(camera->camera_id));
    }
    FillCameraInfo(camera->camera_info_msg, *rectifier, config);

    camera->image_pub = node_->create_publisher<sensor_msgs::msg::Image>(
      config.rgb_image_topic,
      image_qos);
    camera->camera_info_pub = node_->create_publisher<sensor_msgs::msg::CameraInfo>(
      config.camera_info_topic,
      image_qos);

    RCLCPP_INFO(
      node_->get_logger(),
      "[%s] configured /dev/video%d, backend=%s, topic=%s, frame_id=%s",
      camera->name.c_str(),
      camera->camera_id,
      config.driver_config.backend.c_str(),
      config.rgb_image_topic.c_str(),
      camera->frame_id.c_str());

    algorithm_hz_ = std::max(algorithm_hz_, camera->algorithm_hz);
    cameras_.push_back(std::move(camera));
  }

  std::vector<std::string> error_messages;
  camera_manager_->start(&error_messages);
  for (size_t i = 0; i < cameras_.size(); ++i) {
    const bool alive = camera_manager_->isAlive(cameras_[i]->camera_id);
    cameras_[i]->is_alive.store(alive);
    if (alive) {
      cameras_[i]->last_success_time = std::chrono::steady_clock::now();
    } else {
      const std::string error = i < error_messages.size() && !error_messages[i].empty() ?
        error_messages[i] : "unknown error";
      RCLCPP_ERROR(
        node_->get_logger(),
        "[%s] Failed to start /dev/video%d: %s",
        cameras_[i]->name.c_str(),
        cameras_[i]->camera_id,
        error.c_str());
    }
  }

  init_timer_ = node_->create_wall_timer(
    std::chrono::seconds(2), std::bind(&CameraNode::TimerCallback, this));

  StartQuery();
}

void CameraNode::StartQuery()
{
  if (!is_running_.exchange(true)) {
    query_thread_ = std::thread(&CameraNode::QueryCamera, this);
  }
}

void CameraNode::StopQuery()
{
  if (is_running_.exchange(false)) {
    if (query_thread_.joinable()) {
      query_thread_.join();
    }
  }
}

void CameraNode::QueryCamera()
{
  while (rclcpp::ok() && is_running_.load()) {
    QueryCameraOnce();
  }
}

void CameraNode::RequestReconnect(CameraRuntime & camera, const char * reason)
{
  const bool already_requested = camera.reconnect_requested.exchange(true);
  if (!already_requested && reason != nullptr) {
    RCLCPP_WARN(node_->get_logger(), "[%s] %s", camera.name.c_str(), reason);
  }
}

void CameraNode::QueryCameraOnce()
{
  const auto start_time = std::chrono::steady_clock::now();
  const int target_frame_time_ms = 1000 / std::max(1, algorithm_hz_);

  bool any_alive = false;
  for (auto & camera_ptr : cameras_) {
    if (!camera_ptr || !camera_manager_) {
      continue;
    }
    CameraRuntime & camera = *camera_ptr;

    if (camera.reconnect_requested.exchange(false)) {
      std::string error_message;
      if (!camera_manager_->restart(camera.camera_id, &error_message)) {
        camera.is_alive.store(false);
        RCLCPP_ERROR(
          node_->get_logger(),
          "[%s] Camera reconnect failed for /dev/video%d: %s",
          camera.name.c_str(),
          camera.camera_id,
          error_message.c_str());
      } else {
        const auto now = std::chrono::steady_clock::now();
        camera.last_success_time = now;
        camera.reconnect_grace_until = now + kReconnectGracePeriod;
        camera.frame_read_fail_count = 0;
        RCLCPP_INFO(
          node_->get_logger(),
          "[%s] Camera reconnect started for /dev/video%d",
          camera.name.c_str(),
          camera.camera_id);
      }
    }

    CameraFrame camera_frame;
    const bool frame_read_success =
      camera_manager_->getLatestFrame(camera.camera_id, camera_frame);
    if (frame_read_success && camera_frame.seq != camera.last_published_seq) {
      camera.last_success_time = std::chrono::steady_clock::now();
      camera.reconnect_grace_until = camera.last_success_time;
      camera.is_alive.store(true);
      camera.frame_read_fail_count = 0;
      camera.last_published_seq = camera_frame.seq;

      std_msgs::msg::Header header;
      const auto stamp_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        camera_frame.system_stamp.time_since_epoch()).count();
      header.stamp = rclcpp::Time(stamp_ns, RCL_SYSTEM_TIME);
      header.frame_id = camera.frame_id;

      sensor_msgs::msg::Image::SharedPtr img_msg = cv_bridge::CvImage(
        header,
        "bgr8",
        camera_frame.image).toImageMsg();

      camera.image_pub->publish(*img_msg);
      camera.camera_info_msg.header = header;
      camera.camera_info_pub->publish(camera.camera_info_msg);
    } else if (!frame_read_success) {
      const bool in_reconnect_grace =
        std::chrono::steady_clock::now() < camera.reconnect_grace_until;
      if (in_reconnect_grace) {
        any_alive = true;
        continue;
      }
      ++camera.frame_read_fail_count;
      camera.is_alive.store(false);
      if (camera.frame_read_fail_count % 10 == 1) {
        const std::string last_error = camera_manager_->lastError(camera.camera_id);
        RCLCPP_WARN(
          node_->get_logger(),
          "[%s] Failed to get latest frame from camera (count=%d)%s%s",
          camera.name.c_str(),
          camera.frame_read_fail_count,
          last_error.empty() ? "" : ": ",
          last_error.c_str());
      }
    }

    const auto time_since_success = std::chrono::duration_cast<std::chrono::seconds>(
      std::chrono::steady_clock::now() - camera.last_success_time).count();
    if (time_since_success > 5) {
      RequestReconnect(camera, "Camera watchdog: no published frame for more than 5 seconds, scheduling reconnect.");
      camera.frame_read_fail_count = 0;
    } else if (!camera.is_alive.load() && camera.frame_read_fail_count >= 3) {
      RequestReconnect(camera, "Camera read failed repeatedly, scheduling reconnect.");
    }

    any_alive = any_alive || camera.is_alive.load();
  }
  is_alive_.store(any_alive);

  const auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
    std::chrono::steady_clock::now() - start_time).count();
  for (const auto & camera_ptr : cameras_) {
    if (camera_ptr && camera_ptr->debug_mode) {
      RCLCPP_INFO(
        node_->get_logger(),
        "camera publish loop: %lld ms for %zu cameras",
        static_cast<long long>(duration_ms),
        cameras_.size());
      break;
    }
  }

  if (duration_ms < target_frame_time_ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(target_frame_time_ms - duration_ms));
  }
}

void CameraNode::LocalImageDistorted()
{
  if (cameras_.empty() || !cameras_.front() || !cameras_.front()->image_pub) {
    return;
  }

  std_msgs::msg::Header header;
  header.stamp = node_->get_clock()->now();
  header.frame_id = cameras_.front()->frame_id;

  sensor_msgs::msg::Image::SharedPtr img_msg = cv_bridge::CvImage(header, "bgr8", local_image_).toImageMsg();
  cameras_.front()->image_pub->publish(*img_msg);
}

void CameraNode::TimerCallback()
{
  if (!camera_manager_) {
    return;
  }

  for (auto & camera_ptr : cameras_) {
    if (!camera_ptr) {
      continue;
    }
    if (std::chrono::steady_clock::now() < camera_ptr->reconnect_grace_until) {
      continue;
    }
    if (!camera_manager_->isAlive(camera_ptr->camera_id)) {
      camera_ptr->is_alive.store(false);
      RequestReconnect(*camera_ptr, "Camera connection lost. Timer requested reconnect.");
    }
  }
}

int CameraNode::GetHz()
{
  return algorithm_hz_;
}

}  // namespace camera_dev
