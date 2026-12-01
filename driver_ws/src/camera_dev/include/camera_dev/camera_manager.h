#ifndef CAMERA_DEV__CAMERA_MANAGER_H_
#define CAMERA_DEV__CAMERA_MANAGER_H_

#include "camera_dev/camera_config_loader.h"
#include "camera_dev/camera_driver.h"
#include "camera_dev/image_rectifier.h"

#include <memory>
#include <string>
#include <vector>

namespace camera_dev
{

class CameraManager
{
public:
  explicit CameraManager(const std::string & config_file);
  ~CameraManager();

  CameraManager(const CameraManager &) = delete;
  CameraManager & operator=(const CameraManager &) = delete;

  bool start(std::vector<std::string> * error_messages = nullptr);
  void stop();
  bool restart(int camera_id, std::string * error_message = nullptr);

  size_t cameraCount() const;
  std::vector<int> cameraIds() const;
  const std::vector<CameraPipelineConfig> & configs() const;
  const CameraPipelineConfig * config(int camera_id) const;
  const CameraPipelineConfig * config(const std::string & camera_name) const;
  const ImageRectifier * rectifier(int camera_id) const;

  bool isAlive(int camera_id) const;
  std::string lastError(int camera_id) const;
  bool getLatestFrame(int camera_id, CameraFrame & frame) const;
  bool getLatestFrame(const std::string & camera_name, CameraFrame & frame) const;
  bool getRectifiedFrame(int camera_id, CameraFrame & frame) const;
  bool getRectifiedFrame(const std::string & camera_name, CameraFrame & frame) const;

private:
  struct Runtime;

  Runtime * findById(int camera_id);
  const Runtime * findById(int camera_id) const;
  Runtime * findByName(const std::string & camera_name);
  const Runtime * findByName(const std::string & camera_name) const;

  std::string config_file_;
  std::vector<CameraPipelineConfig> configs_;
  std::vector<std::unique_ptr<Runtime>> runtimes_;
};

}  // namespace camera_dev

#endif  // CAMERA_DEV__CAMERA_MANAGER_H_
