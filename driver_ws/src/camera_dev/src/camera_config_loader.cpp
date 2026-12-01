#include "camera_dev/camera_config_loader.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace camera_dev
{
namespace
{

template<typename T>
T ReadValue(const YAML::Node & node, const char * key, const T & fallback)
{
  if (node && node[key]) {
    return node[key].as<T>();
  }
  return fallback;
}

template<typename T>
T ReadValue(
  const YAML::Node & primary,
  const YAML::Node & secondary,
  const char * key,
  const T & fallback)
{
  if (primary && primary[key]) {
    return primary[key].as<T>();
  }
  if (secondary && secondary[key]) {
    return secondary[key].as<T>();
  }
  return fallback;
}

int ReadRequiredCameraId(const YAML::Node & camera_node)
{
  if (camera_node["id"]) {
    return camera_node["id"].as<int>();
  }
  if (camera_node["device_id"]) {
    return camera_node["device_id"].as<int>();
  }
  throw std::runtime_error("camera item must contain id");
}

int ReadAlgorithmHz(const YAML::Node & node, int fallback)
{
  if (node && node["algorithm_hz"]) {
    return std::max(1, node["algorithm_hz"].as<int>());
  }
  if (node && node["algorothm_hz"]) {
    return std::max(1, node["algorothm_hz"].as<int>());
  }
  return std::max(1, fallback);
}

std::string DefaultCameraName(size_t index, int camera_id)
{
  if (index == 0) {
    return "camera";
  }
  return "camera_" + std::to_string(camera_id);
}

std::string DefaultFrameId(const std::string & name)
{
  return name + "_camera_frame";
}

std::string DefaultRgbTopic(const std::string & name)
{
  return "/camera/color/" + name + "_image_raw";
}

std::string DefaultCameraInfoTopic(const std::string & name)
{
  return "/camera/color/" + name + "_camera_info";
}

const YAML::Node RequiredCameraParams(const YAML::Node & camera_node)
{
  if (camera_node && camera_node["camera_params"]) {
    return camera_node["camera_params"];
  }
  const int camera_id = ReadRequiredCameraId(camera_node);
  throw std::runtime_error(
    "camera id " + std::to_string(camera_id) + " missing camera_params");
}

std::string ReadTopic(
  const YAML::Node & camera_node,
  const char * topic_key,
  const std::string & fallback)
{
  if (camera_node && camera_node["pub_topic_name"] && camera_node["pub_topic_name"][topic_key]) {
    return camera_node["pub_topic_name"][topic_key].as<std::string>();
  }
  return fallback;
}

CameraPipelineConfig ParseCameraConfig(
  const YAML::Node & root,
  const YAML::Node & defaults,
  const YAML::Node & camera_node,
  size_t index)
{
  const int camera_id = ReadRequiredCameraId(camera_node);
  CameraPipelineConfig config;
  config.name = ReadValue<std::string>(
    camera_node,
    "name",
    DefaultCameraName(index, camera_id));
  config.frame_id = ReadValue<std::string>(
    camera_node,
    "frame_id",
    DefaultFrameId(config.name));
  config.rgb_image_topic = ReadTopic(camera_node, "rgb_image", DefaultRgbTopic(config.name));
  config.camera_info_topic = ReadTopic(
    camera_node,
    "camera_info",
    DefaultCameraInfoTopic(config.name));

  const int global_algorithm_hz = ReadAlgorithmHz(root, 10);
  config.algorithm_hz = ReadAlgorithmHz(camera_node, global_algorithm_hz);
  config.debug_mode = ReadValue<bool>(
    camera_node,
    "debug_mode",
    ReadValue<bool>(root, "debug_mode", false));

  const int image_width = ReadValue<int>(camera_node, defaults, "image_width", 1920);
  const int image_height = ReadValue<int>(camera_node, defaults, "image_height", 1080);
  const int target_width = ReadValue<int>(camera_node, defaults, "target_width", image_width);
  const int target_height = ReadValue<int>(camera_node, defaults, "target_height", image_height);
  const int source_fps = ReadValue<int>(camera_node, defaults, "fps", 30);

  config.driver_config.device_id = camera_id;
  config.driver_config.width = image_width;
  config.driver_config.height = image_height;
  config.driver_config.output_width = target_width;
  config.driver_config.output_height = target_height;
  config.driver_config.source_fps = source_fps;
  config.driver_config.convert_fps = std::min(source_fps, config.algorithm_hz);
  config.driver_config.pull_timeout_ms = ReadValue<int>(
    camera_node,
    defaults,
    "pull_timeout_ms",
    500);
  config.driver_config.drop_before_convert = ReadValue<bool>(
    camera_node,
    defaults,
    "drop_before_convert",
    true);
  config.driver_config.input_format = ReadValue<std::string>(
    camera_node,
    defaults,
    "input_format",
    "UYVY");
  config.driver_config.backend = ReadValue<std::string>(
    camera_node,
    defaults,
    "backend",
    "gstreamer");
  if (
    config.driver_config.backend != "gstreamer" &&
    config.driver_config.backend != "v4l2_cuda")
  {
    throw std::runtime_error(
            "camera id " + std::to_string(camera_id) +
            " has unsupported backend: " + config.driver_config.backend);
  }

  const YAML::Node params_node = RequiredCameraParams(camera_node);
  config.rectifier_config.source_width = image_width;
  config.rectifier_config.source_height = image_height;
  config.rectifier_config.target_width = target_width;
  config.rectifier_config.target_height = target_height;
  config.rectifier_config.fx = params_node["fx"].as<double>();
  config.rectifier_config.fy = params_node["fy"].as<double>();
  config.rectifier_config.cx = params_node["cx"].as<double>();
  config.rectifier_config.cy = params_node["cy"].as<double>();
  config.rectifier_config.k1 = params_node["ra_distortion1"].as<double>();
  config.rectifier_config.k2 = params_node["ra_distortion2"].as<double>();
  config.rectifier_config.p1 = params_node["tan_distortion1"].as<double>();
  config.rectifier_config.p2 = params_node["tan_distortion2"].as<double>();
  config.rectifier_config.k3 = ReadValue<double>(params_node, "ra_distortion3", 0.0);
  config.rectifier_config.use_gpu = ReadValue<bool>(
    camera_node,
    defaults,
    "use_gpu",
    true);

  return config;
}

}  // namespace

std::vector<CameraPipelineConfig> LoadCameraPipelineConfigs(const std::string & config_file)
{
  const YAML::Node root = YAML::LoadFile(config_file);
  const YAML::Node cameras = root["cameras"];
  if (!cameras || !cameras.IsSequence() || cameras.size() == 0) {
    throw std::runtime_error("camera yaml must contain non-empty cameras[]");
  }

  std::vector<CameraPipelineConfig> configs;
  configs.reserve(cameras.size());
  const YAML::Node defaults = root["camera_defaults"];
  for (size_t i = 0; i < cameras.size(); ++i) {
    configs.push_back(ParseCameraConfig(root, defaults, cameras[i], i));
  }
  return configs;
}

CameraPipelineConfig LoadCameraPipelineConfigById(
  const std::string & config_file,
  int camera_id)
{
  const auto configs = LoadCameraPipelineConfigs(config_file);
  for (const auto & config : configs) {
    if (config.driver_config.device_id == camera_id) {
      return config;
    }
  }
  throw std::runtime_error("camera id not found in yaml: " + std::to_string(camera_id));
}

CameraPipelineConfig LoadCameraPipelineConfigByName(
  const std::string & config_file,
  const std::string & camera_name)
{
  const auto configs = LoadCameraPipelineConfigs(config_file);
  for (const auto & config : configs) {
    if (config.name == camera_name) {
      return config;
    }
  }
  throw std::runtime_error("camera name not found in yaml: " + camera_name);
}

std::unique_ptr<CameraDriver> CreateCameraDriverFromYaml(
  const std::string & config_file,
  int camera_id)
{
  const auto config = LoadCameraPipelineConfigById(config_file, camera_id);
  return std::make_unique<CameraDriver>(
    config.driver_config, config.rectifier_config);
}

std::unique_ptr<CameraDriver> CreateCameraDriverFromYaml(
  const std::string & config_file,
  const std::string & camera_name)
{
  const auto config = LoadCameraPipelineConfigByName(config_file, camera_name);
  return std::make_unique<CameraDriver>(
    config.driver_config, config.rectifier_config);
}

std::unique_ptr<ImageRectifier> CreateImageRectifierFromYaml(
  const std::string & config_file,
  int camera_id)
{
  const auto config = LoadCameraPipelineConfigById(config_file, camera_id);
  return std::make_unique<ImageRectifier>(config.rectifier_config);
}

std::unique_ptr<ImageRectifier> CreateImageRectifierFromYaml(
  const std::string & config_file,
  const std::string & camera_name)
{
  const auto config = LoadCameraPipelineConfigByName(config_file, camera_name);
  return std::make_unique<ImageRectifier>(config.rectifier_config);
}

}  // namespace camera_dev
