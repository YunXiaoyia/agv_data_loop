#ifndef CAMERA_DEV__CAMERA_NODE_HPP_
#define CAMERA_DEV__CAMERA_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <opencv2/opencv.hpp>
#include "camera_dev/camera_config_loader.h"
#include "camera_dev/camera_manager.h"
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <atomic>
#include <chrono>
#include <vector>

namespace camera_dev
{

class CameraNode
{
public:
  explicit CameraNode(rclcpp::Node::SharedPtr node);
  ~CameraNode();
  void QueryCameraOnce();
  void LocalImageDistorted();
  int GetHz();
private:
  struct CameraRuntime
  {
    std::string name;
    std::string frame_id;
    int camera_id = 0;
    int algorithm_hz = 10;
    bool debug_mode = false;
    int frame_read_fail_count = 0;
    std::chrono::steady_clock::time_point last_success_time;
    std::chrono::steady_clock::time_point reconnect_grace_until;
    uint64_t last_published_seq = 0;
    std::atomic<bool> is_alive {false};
    std::atomic<bool> reconnect_requested {false};
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_pub;
    sensor_msgs::msg::CameraInfo camera_info_msg;
  };

  void Init();
  void StartQuery();
  void StopQuery();
  void QueryCamera();
  void RequestReconnect(CameraRuntime & camera, const char * reason);
  void TimerCallback();

  rclcpp::Node::SharedPtr node_;
  std::thread query_thread_;
  std::atomic<bool> is_alive_;
  std::atomic<bool> is_running_;

  int algorithm_hz_;
  std::unique_ptr<CameraManager> camera_manager_;
  std::vector<std::unique_ptr<CameraRuntime>> cameras_;
  rclcpp::TimerBase::SharedPtr init_timer_;

  cv::Mat local_image_;
};

}  // namespace camera_dev

#endif  // CAMERA_DEV__CAMERA_NODE_HPP_
