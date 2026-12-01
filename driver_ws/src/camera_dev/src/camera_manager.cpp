#include "camera_dev/camera_manager.h"

#include <algorithm>

namespace camera_dev
{
struct CameraManager::Runtime
{
  CameraPipelineConfig config;
  std::unique_ptr<CameraDriver> driver;
  std::unique_ptr<ImageRectifier> rectifier;
};

CameraManager::CameraManager(const std::string & config_file)
: config_file_(config_file),
  configs_(LoadCameraPipelineConfigs(config_file))
{
  runtimes_.reserve(configs_.size());
  for (const auto & config : configs_) {
    auto runtime = std::make_unique<Runtime>();
    runtime->config = config;
    runtime->driver = std::make_unique<CameraDriver>(
      config.driver_config, config.rectifier_config);
    runtime->rectifier = std::make_unique<ImageRectifier>(config.rectifier_config);
    runtimes_.push_back(std::move(runtime));
  }
}

CameraManager::~CameraManager()
{
  stop();
}

bool CameraManager::start(std::vector<std::string> * error_messages)
{
  bool all_started = true;
  if (error_messages != nullptr) {
    error_messages->clear();
    error_messages->reserve(runtimes_.size());
  }

  for (auto & runtime : runtimes_) {
    std::string error_message;
    const bool started = runtime->driver->start(&error_message);
    all_started = all_started && started;
    if (error_messages != nullptr) {
      error_messages->push_back(error_message);
    }
  }
  return all_started;
}

void CameraManager::stop()
{
  for (auto & runtime : runtimes_) {
    runtime->driver->stop();
  }
}

bool CameraManager::restart(int camera_id, std::string * error_message)
{
  Runtime * runtime = findById(camera_id);
  if (runtime == nullptr) {
    if (error_message != nullptr) {
      *error_message = "camera id not found";
    }
    return false;
  }

  runtime->driver->stop();
  return runtime->driver->start(error_message);
}

size_t CameraManager::cameraCount() const
{
  return runtimes_.size();
}

std::vector<int> CameraManager::cameraIds() const
{
  std::vector<int> ids;
  ids.reserve(runtimes_.size());
  for (const auto & runtime : runtimes_) {
    ids.push_back(runtime->config.driver_config.device_id);
  }
  return ids;
}

const std::vector<CameraPipelineConfig> & CameraManager::configs() const
{
  return configs_;
}

const CameraPipelineConfig * CameraManager::config(int camera_id) const
{
  const Runtime * runtime = findById(camera_id);
  return runtime == nullptr ? nullptr : &runtime->config;
}

const CameraPipelineConfig * CameraManager::config(const std::string & camera_name) const
{
  const Runtime * runtime = findByName(camera_name);
  return runtime == nullptr ? nullptr : &runtime->config;
}

const ImageRectifier * CameraManager::rectifier(int camera_id) const
{
  const Runtime * runtime = findById(camera_id);
  return runtime == nullptr ? nullptr : runtime->rectifier.get();
}

bool CameraManager::isAlive(int camera_id) const
{
  const Runtime * runtime = findById(camera_id);
  return runtime != nullptr && runtime->driver->isAlive();
}

std::string CameraManager::lastError(int camera_id) const
{
  const Runtime * runtime = findById(camera_id);
  return runtime == nullptr ? "camera id not found" : runtime->driver->lastError();
}

bool CameraManager::getLatestFrame(int camera_id, CameraFrame & frame) const
{
  return getRectifiedFrame(camera_id, frame);
}

bool CameraManager::getLatestFrame(const std::string & camera_name, CameraFrame & frame) const
{
  return getRectifiedFrame(camera_name, frame);
}

bool CameraManager::getRectifiedFrame(int camera_id, CameraFrame & frame) const
{
  const Runtime * runtime = findById(camera_id);
  if (runtime == nullptr || !runtime->driver->getLatestFrame(frame)) {
    return false;
  }
  if (frame.rectified) {
    return true;
  }

  cv::Mat output;
  if (!runtime->rectifier->rectify(frame.image, output)) {
    return false;
  }
  frame.image = output;
  return true;
}

bool CameraManager::getRectifiedFrame(
  const std::string & camera_name,
  CameraFrame & frame) const
{
  const Runtime * runtime = findByName(camera_name);
  if (runtime == nullptr) {
    return false;
  }
  return getRectifiedFrame(runtime->config.driver_config.device_id, frame);
}

CameraManager::Runtime * CameraManager::findById(int camera_id)
{
  const auto iter = std::find_if(
    runtimes_.begin(),
    runtimes_.end(),
    [camera_id](const std::unique_ptr<Runtime> & runtime) {
      return runtime->config.driver_config.device_id == camera_id;
    });
  return iter == runtimes_.end() ? nullptr : iter->get();
}

const CameraManager::Runtime * CameraManager::findById(int camera_id) const
{
  const auto iter = std::find_if(
    runtimes_.begin(),
    runtimes_.end(),
    [camera_id](const std::unique_ptr<Runtime> & runtime) {
      return runtime->config.driver_config.device_id == camera_id;
    });
  return iter == runtimes_.end() ? nullptr : iter->get();
}

CameraManager::Runtime * CameraManager::findByName(const std::string & camera_name)
{
  const auto iter = std::find_if(
    runtimes_.begin(),
    runtimes_.end(),
    [&camera_name](const std::unique_ptr<Runtime> & runtime) {
      return runtime->config.name == camera_name;
    });
  return iter == runtimes_.end() ? nullptr : iter->get();
}

const CameraManager::Runtime * CameraManager::findByName(const std::string & camera_name) const
{
  const auto iter = std::find_if(
    runtimes_.begin(),
    runtimes_.end(),
    [&camera_name](const std::unique_ptr<Runtime> & runtime) {
      return runtime->config.name == camera_name;
    });
  return iter == runtimes_.end() ? nullptr : iter->get();
}

}  // namespace camera_dev
