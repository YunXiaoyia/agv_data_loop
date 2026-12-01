#ifndef CAMERA_DEV__CAMERA_CONFIG_LOADER_H_
#define CAMERA_DEV__CAMERA_CONFIG_LOADER_H_

#include "camera_dev/camera_driver.h"
#include "camera_dev/image_rectifier.h"

#include <memory>
#include <string>
#include <vector>

namespace camera_dev
{

struct CameraPipelineConfig
{
  std::string name;
  std::string frame_id;
  std::string rgb_image_topic;
  std::string camera_info_topic;
  int algorithm_hz = 10;
  bool debug_mode = false;
  CameraConfig driver_config;
  RectifierConfig rectifier_config;
};

std::vector<CameraPipelineConfig> LoadCameraPipelineConfigs(const std::string & config_file);
CameraPipelineConfig LoadCameraPipelineConfigById(const std::string & config_file, int camera_id);
CameraPipelineConfig LoadCameraPipelineConfigByName(
  const std::string & config_file,
  const std::string & camera_name);

std::unique_ptr<CameraDriver> CreateCameraDriverFromYaml(
  const std::string & config_file,
  int camera_id);
std::unique_ptr<CameraDriver> CreateCameraDriverFromYaml(
  const std::string & config_file,
  const std::string & camera_name);
std::unique_ptr<ImageRectifier> CreateImageRectifierFromYaml(
  const std::string & config_file,
  int camera_id);
std::unique_ptr<ImageRectifier> CreateImageRectifierFromYaml(
  const std::string & config_file,
  const std::string & camera_name);

}  // namespace camera_dev

#endif  // CAMERA_DEV__CAMERA_CONFIG_LOADER_H_
