# Camera Driver 接口说明

## 结论

现在只有一种推荐 yaml 格式：`cameras[]`。

`cameras[]` 里写几个相机，驱动就加载几个相机：

```yaml
cameras:
  - name: front
    id: 0
    camera_params:
      fx: 1031.250565
      cx: 966.067996
      fy: 1033.721565
      cy: 539.400194
      ra_distortion1: -0.307331
      ra_distortion2: 0.067520
      tan_distortion1: 0.002521
      tan_distortion2: -0.001510

  - name: left
    id: 1
    camera_params:
      fx: 1000.0
      cx: 960.0
      fy: 1000.0
      cy: 540.0
      ra_distortion1: -0.30
      ra_distortion2: 0.06
      tan_distortion1: 0.0
      tan_distortion2: 0.0

  - name: right
    id: 2
    camera_params:
      fx: 1000.0
      cx: 960.0
      fy: 1000.0
      cy: 540.0
      ra_distortion1: -0.30
      ra_distortion2: 0.06
      tan_distortion1: 0.0
      tan_distortion2: 0.0
```

调用接口时不需要再传内参、畸变、分辨率、topic。配置由 launch 传入节点，取图接口只按相机 id 取图：

```cpp
camera_dev::CameraManager cameras(config_file_from_launch);
cameras.start();

camera_dev::CameraFrame frame;
if (cameras.getRectifiedFrame(0, frame)) {
  cv::Mat rectified = frame.image;
}
```

`getLatestFrame()` 也会返回同样的去畸变图，保留这个名字只是为了兼容旧调用。

## YAML 格式

示例文件：

```text
camera_dev/config/camera_dev_params_3cam.yaml
```

最小三相机格式：

```yaml
algorothm_hz: 10
debug_mode: false

camera_defaults:
  image_width: 1920
  image_height: 1080
  target_width: 1920
  target_height: 1080
  fps: 30
  drop_before_convert: true
  input_format: UYVY
  backend: v4l2_cuda
  use_gpu: true

cameras:
  - name: front
    id: 0
    camera_params:
      fx: 1031.250565
      cx: 966.067996
      fy: 1033.721565
      cy: 539.400194
      ra_distortion1: -0.307331
      ra_distortion2: 0.067520
      tan_distortion1: 0.002521
      tan_distortion2: -0.001510

  - name: left
    id: 1
    camera_params:
      fx: 1000.0
      cx: 960.0
      fy: 1000.0
      cy: 540.0
      ra_distortion1: -0.30
      ra_distortion2: 0.06
      tan_distortion1: 0.0
      tan_distortion2: 0.0

  - name: right
    id: 2
    camera_params:
      fx: 1000.0
      cx: 960.0
      fy: 1000.0
      cy: 540.0
      ra_distortion1: -0.30
      ra_distortion2: 0.06
      tan_distortion1: 0.0
      tan_distortion2: 0.0
```

一相机就只写一项，但这一项也要有自己的 `camera_params`：

```yaml
cameras:
  - name: front
    id: 0
    camera_params:
      fx: 1031.250565
      cx: 966.067996
      fy: 1033.721565
      cy: 539.400194
      ra_distortion1: -0.307331
      ra_distortion2: 0.067520
      tan_distortion1: 0.002521
      tan_distortion2: -0.001510
```

`id` 对应 `/dev/video{id}`。例如 `id: 2` 对应 `/dev/video2`。

## 默认规则

每个相机写 `name + id + camera_params` 时，其他字段自动生成：

- `frame_id`: `{name}_camera_frame`
- 图像 topic: `/{name}_camera/color/image_raw`
- CameraInfo topic: `/{name}_camera/color/camera_info`
- 分辨率、fps、格式：来自 `camera_defaults`
- 内参和畸变：来自该相机自己的 `camera_params`

例如：

```yaml
- name: front
  id: 0
  camera_params:
    fx: 1031.250565
    cx: 966.067996
    fy: 1033.721565
    cy: 539.400194
    ra_distortion1: -0.307331
    ra_distortion2: 0.067520
    tan_distortion1: 0.002521
    tan_distortion2: -0.001510
```

会得到：

```text
/dev/video0
front_camera_frame
/front_camera/color/image_raw
/front_camera/color/camera_info
```

## 每路相机内参

每路相机的内参通常都不同，所以 `camera_params` 是每个 `cameras[]` 条目的必填字段。接口调用时仍然只传 id，驱动会按 id 找到对应相机项并读取这一套内参。

每路也可以覆盖：

- `image_width`
- `image_height`
- `target_width`
- `target_height`
- `fps`
- `drop_before_convert`
- `input_format`
- `backend`：`v4l2_cuda` 或 `gstreamer`
- `algorithm_hz` 或旧拼写 `algorothm_hz`
- `debug_mode`
- `frame_id`
- `pub_topic_name.rgb_image`
- `pub_topic_name.camera_info`

## 主要接口

头文件：

```cpp
#include "camera_dev/camera_manager.h"
```

类：

```cpp
class CameraManager
{
public:
  explicit CameraManager(const std::string & config_file);

  bool start(std::vector<std::string> * error_messages = nullptr);
  void stop();
  bool restart(int camera_id, std::string * error_message = nullptr);

  size_t cameraCount() const;
  std::vector<int> cameraIds() const;

  bool isAlive(int camera_id) const;
  bool getLatestFrame(int camera_id, CameraFrame & frame) const;
  bool getRectifiedFrame(int camera_id, CameraFrame & frame) const;
};
```

`CameraFrame`：

```cpp
struct CameraFrame
{
  int device_id = 0;
  uint64_t seq = 0;
  cv::Mat image;
  bool rectified = false;
  std::chrono::steady_clock::time_point steady_stamp;
  std::chrono::system_clock::time_point system_stamp;
};
```

## obstacle_detect 使用方式

`CMakeLists.txt`：

```cmake
find_package(camera_dev REQUIRED)

target_link_libraries(${PROJECT_NAME}_node
  camera_manager
)
```

`package.xml`：

```xml
<depend>camera_dev</depend>
```

C++：

```cpp
#include "camera_dev/camera_manager.h"

camera_dev::CameraManager cameras(config_file_from_launch);
cameras.start();

camera_dev::CameraFrame front;
if (cameras.getLatestFrame(0, front)) {
  yolo_runner_->run(front.image, seg_image, instances);
}
```

如果要去畸变图：

```cpp
camera_dev::CameraFrame front;
if (cameras.getRectifiedFrame(0, front)) {
  yolo_runner_->run(front.image, seg_image, instances);
}
```

## ROS 节点

`camera_dev_node` 使用 launch 参数 `config_file` 创建 `CameraManager`，所以 yaml 读取入口只在 launch 配置里。

启动：

```bash
ros2 launch camera_dev camera_node.launch.py
```

显式三相机启动：

```bash
ros2 launch camera_dev camera_node_3cam.launch.py
```

## 当前限制

- 当前输出是 CPU BGR `cv::Mat`。
- `getLatestFrame(id, frame)` 是最新帧缓存，适合感知只处理最新图；不是逐帧队列。
- 时间戳是主机软件时间戳，不是相机硬件时间戳。
- `v4l2_cuda` 后端只在具备 Jetson Multimedia API、CUDA EGL 和 CUDA 版
  OpenCV 的目标机上启用。
- `v4l2_cuda` 链路为 V4L2 DMABUF → VIC RGBA → CUDA remap →
  CUDA BGR → 一次 CPU 下载；ROS 2 消息序列化仍可能产生一次复制。
- `gstreamer` 后端继续作为回退路径，并使用原有 OpenCV
  CPU/CUDA 去畸变实现。
