# AGV 独立数据闭环采集包 (`agv_data_loop`)

> **定位**：面向高举升夹抱叉车（及通用线控 AGV）的独立多模态数据采集套件，自带 **SocketCAN 底盘/惯导解析、相机与激光雷达 ROS2 驱动源码 (`driver_ws`)、CycloneDDS 16MB 与 `socket_hook` 配置、DBC 协议库、10Hz 时间对齐、SQLite 本地索引及断点续传**。  
> **适用场景**：VLA / 模仿学习 / 端到端策略训练数据采集、实车人工接管（Corner Case）回溯挖掘、日常作业录包归档。

---

## 目录

1. [为什么重构剥离 & 核心设计决策](#1-为什么重构剥离--核心设计决策)
2. [目录结构与模块职责](#2-目录结构与模块职责)
3. [底层硬件与传感器解析细节（CAN / 惯导 / 相机 / 雷达）](#3-底层硬件与传感器解析细节can--惯导--相机--雷达)
4. [多传感器时间对齐、接管回溯与自动分片机制](#4-多传感器时间对齐接管回溯与自动分片机制)
5. [Episode 数据字典与存储规范（算法训练侧必读）](#5-episode-数据字典与存储规范算法训练侧必读)
6. [完整性校验、SQLite 数据库与双通道断点续传](#6-完整性校验sqlite-数据库与双通道断点续传)
7. [部署、启动、CLI 参数与配置文件详解](#7-部署启动cli-参数与配置文件详解)
8. [Web 控制台操作与外部调用 REST API](#8-web-控制台操作与外部调用-rest-api)
9. [开发测试、二次扩展与常见问题排查](#9-开发测试二次扩展与常见问题排查)

---

## 1. 为什么重构剥离 & 核心设计决策

早期工程内混杂了 `src/data_collector`（V1）与半成品 `src/data_close`（V2），存在必须随主工程 `colcon build` 编译、依赖自定义消息（`wirecontrol_msgs` / `location_msgs`）、跨 DDS 域收不到话题、30Hz 全量解码撑爆 Jetson CPU、缺少本地数据库与可视化状态管理等问题。

本工具从架构上做了彻底解耦与闭环升级：

| 维度 | 设计决策 | 工程收益 |
| :--- | :--- | :--- |
| **编译隔离** | 置于 `tools/agv_data_loop/`，内置 `COLCON_IGNORE` + `CATKIN_IGNORE` | 无论执行 `colcon build --base-paths src` 还是根目录 `colcon build` 均 **100% 不参与编译**；拉代码即运行 |
| **底盘与惯导采集** | Linux `SocketCAN` (`PF_CAN, SOCK_RAW`) **只读旁路监听**，内置二进制协议与 `.dbc` 解析器 | 零自定义 ROS 消息依赖；只 `recv` 不 `send`，绝不干扰实车线控；天然绕开 FastRTPS 与 CycloneDDS 隔离墙 |
| **相机与雷达采集** | **双模式**：① 订阅系统 `/opt/ros/foxy` 标准消息（自动匹配 QoS）；② `V4L2` 直采 `/dev/video*` | 既能与现有感知栈共存，也能在不开任何 ROS 节点时独立采图；回调内**零解码惰性引用**，仅对齐命中的 10Hz 帧才解码，CPU 大幅降低 |
| **时间同步** | 默认 **10.0 Hz** 主传感器锚定 + 严格单调递增锁 + `1.0s` 有界保持 (`hold`) | 彻底杜绝主相机卡死导致的重复时间戳，也避免传感器拔线后无限冻结旧车速 |
| **接管打标** | 自动检测 `Auto(1) → Manual(0)` 边沿及人工打标按钮，执行 **`[k - W, k + W]` 前后窗口回溯置位** | 接管发生前 `3s`（犯错酝酿期）和接管后 `3s`（人工救车动作）完整保留 `takeover_flag = 1` |
| **落盘格式** | **双层同存 Zarr v2 + 锁步 MP4**：顶层 `10Hz` 严格对齐，同时在 `raw_streams/` 保留 `100~210Hz` 原生 CAN/惯导全量流 | 训 VLA/模仿学习直接按下标 `t` 零插值读取；做点云去畸变、SLAM 定位或动力学辨识直接读 `raw_streams/` 全量高频轨迹（额外体积 `<1%`） |
| **闭环管理** | 内置 **SQLite (`catalog.db`)** WAL 模式数据库 + 后台上传队列 + 磁盘水位线 GC | 接管/打标重点包**自动插队优先上传**；断网指数退避重连；磁盘超阈值自动清理已上传普通包并保护重点包 |
| **运行依赖** | 最低仅需 Python 3.8+、`numpy`、`PyYAML`（Web 服务、MP4 封装、Zarr v2 读写均内置纯标准库兜底） | 车端离线工控机无需折腾 `pip` 装 `fastapi` / `requests`，有硬件编码器（Jetson NVENC / FFmpeg / OpenCV）时自动加速 |

---

## 2. 目录结构与模块职责

```text
agv_data_loop/
├── start.sh                        # 顶层统一启动入口 (支持 --profile / --with-can / --with-drivers / --sim / --background)
├── pyproject.toml                  # Python 包定义与命令行入口 (agv-data-loop / agv-loop-validate)
├── configs/
│   ├── profiles/
│   │   ├── clamp_newcar.yaml       # 新夹抱车实车配置 (can1 底盘 + can2 华测惯导 + 3路相机 + 5路雷达)
│   │   ├── clamp_oldcar.yaml       # 旧夹抱车实车配置 (can0 底盘 + can1 华测惯导 + 3路相机 + 3路雷达)
│   │   └── demo_sim.yaml           # 全链路离线仿真配置 (无硬件 PC 直接体验采集/接管/校验/上传)
│   ├── dbc/                        # 独立内置 DBC 协议文件库 (HuaCe_620.dbc, kk_wiredcontrol.dbc 等)
│   └── dds/                        # 内置 CycloneDDS 16MB 配置 (lidar_dds_config.xml)、socket_hook.c 与 sysctl 配置
├── deploy/
│   ├── start_tool.sh               # 核心启动脚本 (自动注入内置 DDS 配置、环境只读体检、防重检测、低优先级启动)
│   ├── can_up.sh                   # 独立 SocketCAN 网卡检查与安全拉起脚本 (按 profile 读取通道与波特率，已 UP 不重置)
│   ├── setup_dds_and_hooks.sh      # 编译 socket_hook.so 动态库与可选应用 16MB UDP 内核缓冲参数
│   ├── build_drivers.sh            # 一键编译 driver_ws 下的相机与激光雷达 ROS2 驱动
│   ├── start_drivers.sh            # 独立启停相机与雷达 ROS2 驱动 (优先使用 ./driver_ws，兼容回退车端已有工作空间)
│   ├── install_jetson.sh           # 一键初始化环境、生成桌面快捷图标与 systemd 服务文件
│   ├── agv-data-loop.desktop       # Ubuntu 桌面图标模板
│   └── agv-data-loop.service       # systemd 开机自启后台服务模板
├── driver_ws/                      # 自带独立 ROS2 传感器驱动工作空间 (不含规划/控制/决策业务代码)
│   └── src/
│       ├── camera_dev/             # 多路相机 V4L2/CUDA 驱动 (含新车 3 路与旧车 3 路参数配置)
│       ├── vision_opencv-foxy/     # cv_bridge / image_geometry 依赖
│       ├── rslidar_msg/            # 速腾激光雷达消息定义
│       ├── rslidar_sdk/            # 速腾 RSHELIOS / RSAIRY 激光雷达驱动
│       └── livox_ros_driver2/      # Livox Mid360 激光雷达驱动
├── scripts/
│   ├── read_episode_demo.py        # 离线读取、抽样打印与校验单个 Episode 的演示脚本
│   └── export_to_pcd.py            # 按需将 Zarr 点云导出为标准 Binary/ASCII .pcd 文件
├── src/agv_data_loop/
│   ├── config.py                   # 配置加载、Profile 与 DBC 相对路径解析、运行期 JSON 热保存
│   ├── collectors/                 # 【多源采集与驱动管理层】
│   │   ├── can_utils.py            # Linux SocketCAN 只读重连监听、大端位域提取器、通用 .dbc 规则解析器
│   │   ├── can_manager.py          # SocketCAN 网卡在线状态检查与安全非破坏式拉起
│   │   ├── can_chassis.py          # 嘉宝新/旧车底盘与属具 CAN 报文解析 (0x201~0x204, 0x206, 0x209, 0x215)
│   │   ├── can_ins_rtk.py          # 华测惯导 CAN 解析 (0x320~0x32E) + 车体坐标转换 + WGS84→UTM 杆臂定位
│   │   ├── ros2_std_bridge.py      # 免编译 ROS2 标准消息桥 (自动 QoS 匹配、按需订阅、惰性解码)
│   │   ├── v4l2_camera.py          # V4L2 (/dev/video*) 独立相机直采与可选内参去畸变
│   │   ├── perception_launcher.py  # 优先发现内置 ./driver_ws 并按需拉起/管理 ROS2 相机与雷达驱动
│   │   └── sim_generator.py        # 全链路硬件仿真器 (合成二进制 CAN 报文、动态画面与 3D 点云)
│   ├── core/                       # 【时间同步与存储核心】
│   ├── catalog/                    # SQLite 本地数据库 (catalog.db)
│   ├── uploader/                   # HTTP 分片断点续传与本地外接盘同步驱动
│   └── app/                        # Web 控制台与 CLI (server.py / cli.py / static/index.html)
└── tests/                          # 自动化单元测试、协议回归测试与端到端闭环集成测试
```

---

## 3. 底层硬件与传感器解析细节（CAN / 惯导 / 相机 / 雷达）

### 3.1 底盘与货叉/夹抱臂 CAN 协议 (`can_chassis.py`)

通过 Linux `SocketCAN` 直接旁路读取（新车默认 `can1 @ 500kbps` `jiabao_new`，旧车默认 `can0 @ 500kbps` `jiabao_old`），与主工程 `can_ori_publisher_new.cpp` / `can_ori_publisher.cpp` 字节级完全一致，并**统一换算为国际标准单位（米 `m`、度 `deg`、米每秒 `m/s`）**：

| CAN ID | 适用车型 | 字节位 (Little-Endian) | 原始物理含义与换算公式 | 写入目标字段 |
| :--- | :--- | :--- | :--- | :--- |
| **`0x201`** | 新车 & 旧车 | `Byte0 [1:0]`<br>`Byte0 [3:2]`<br>`Byte0 [5:4]`<br>`Byte1..2` (`int16`)<br>`Byte4..5` (`uint16`) | `drive_mode`: `0`=手动, `1`=自动, `2`=遥控<br>`gear`: `0`=P, `1`=R(倒挡), `2`=N, `3`=D(前进)<br>`e_stop`: 非 0 表示急停触发<br>`steering_deg = raw * 0.01` (°)<br>`speed_mps = (-1 if gear==1 else +1) * raw * 0.001` (带符号 m/s) | `context/drive_mode`<br>`chassis[4]`<br>`context/e_stop`<br>`chassis[0]`<br>`chassis[1]` |
| **`0x202`** | 新车 & 旧车 | `Byte0..3` (`4×int8`)<br>`Byte4..7` (`int32`) | 任一非 0 则 `fault = 1`<br>`mileage_km = raw * 0.1` (km, 供界面监控) | `context/fault`<br>UI 实时状态 |
| **`0x203`** | 新车 & 旧车 | `Byte0..1` (`uint16`)<br>`Byte6` (`uint8`) | `brake_mpa = raw * 0.05` (MPa)<br>`soc_pct = float(Byte6)` (%) | `chassis[3]`<br>UI 实时电量 |
| **`0x204`** | 新车 & 旧车 | `Byte1..4` (`int32`)<br>`Byte5..6` (`int16`) | `fork_height_m = (raw_mm - 330.0) * 0.001` (m，减前轮半半径 330mm)<br>`pitch_raw = float(raw)` (俯仰油缸传感器原始值) | `arm[0]`<br>`arm[1]` |
| **`0x215`** | **仅新车** (`jiabao_new`) | `Byte0..1` (`uint16`)<br>`Byte2..3` (`uint16`) | `left_travel_m = left_mm * 0.001` (m)<br>`right_travel_m = right_mm * 0.001` (m)<br>`clamp_width_m = (left_mm + right_mm + 670.0) * 0.001` (m)<br>`lateral_shift_m = 0.5 * (right_travel_m - left_travel_m)` (m) | `arm[4]`<br>`arm[5]`<br>`arm[2]`<br>`arm[3]` |
| **`0x206`** | **仅旧车** (`jiabao_old`) | `Byte0..1` (`int16`)<br>`Byte2..3` (`int16`) | `clamp_width_m = (raw_mm + 610.0) * 0.001` (m)<br>`lateral_shift_m = lat_mm * 0.001` (m) | `arm[2]`<br>`arm[3]` |
| **`0x209`** | **仅旧车** (`jiabao_old`) | `Byte0..1` (`uint16`)<br>`Byte2..3` (`uint16`) | `left_travel_m = left_mm * 0.001` (m)<br>`right_travel_m = right_mm * 0.001` (m) | `arm[4]`<br>`arm[5]` |
| **`0x210`** | 新车 & 旧车（控制指令） | `Byte0 [5]`, `[7:6]`<br>`Byte1..2` (`uint16`)<br>`Byte4..5` (`int16`)<br>`Byte6` (旧车制动) | `wire_enable`, `target_gear` (`0=P,1=R,2=N,3=D`)<br>`target_speed_mps` (R 挡取负)<br>`target_steering_deg = raw * 0.01`<br>`target_brake_mpa` (旧车 `(Byte6>>1)*0.1`) | `action_cmd[12]`, `[3]`<br>`action_cmd[1]`<br>`action_cmd[0]`<br>`action_cmd[2]` |
| **`0x220`** | 新车 & 旧车（控制指令） | `Byte0`, `Byte1..2` (`int16`)<br>`Byte3`, `Byte4..5` (`uint16`) | `fork_mode`, `target_fork_height_m = (raw - 330)*0.001`<br>`tilt_mode`, `target_tilt_raw` | `action_cmd[4..7]` |
| **`0x230` / `0x240`** | **仅新车**（控制指令） | `0x230`: `Byte0`, `Byte1..2` (`int16`)<br>`0x240`: `Byte3`, `Byte4..5` (`int16`) | `lateral_mode`, `target_lateral_m = raw * 0.001` (**右传感器目标行程**)<br>`clamp_mode`, `target_clamp_width_m = (raw + 670)*0.001` | `action_cmd[10..11]`<br>`action_cmd[8..9]` |
| **`0x221`** | **仅旧车**（控制指令） | `Byte0`, `Byte1..2` (`int16`), `Byte3..4` (`int16`) | `clamp_mode`, `target_clamp_width_m = (raw + 610)*0.001`, `target_lateral_m = raw * 0.001` | `action_cmd[8..11]` |

> **扩展其他车型底盘**：在 YAML 中设置 `protocol: "dbc"` 并指定 `dbc_path: "path/to/vehicle.dbc"`，内置的 `DbcRuleSet` 支持解析标准 Intel (`@1`) / Motorola (`@0`) 有符号与无符号信号（自动识别 11 位标准帧与 `0x80000000` 29 位扩展帧）。

---

### 3.2 华测惯导 IMU / RTK CAN 协议与车体/地图坐标解算 (`can_ins_rtk.py`)

默认监听：**新车 `can2 @ 250kbps` / 旧车 `can1 @ 250kbps`**。华测协议采用**大端位串切片**（`Byte0` 的最高位 MSB 为 `bit 0`，64 位拼接后按位截取补码），与实车固件发送的 `800~814`（`0x320~0x32E`）严格对齐（注：车端固件实发 ID 为 `810/813/814`，与旧版静态 `HuaCe_620.dbc` 中的 `797/798/799` 不同，本工具按实车固件解析）：

| 十进制 ID (Hex) | 位域切片 `(start_bit, len, signed, scale)` | 车体坐标系转换与物理落盘说明 |
| :--- | :--- | :--- |
| **`800` (`0x320`)** | `week`: `(0, 16, U, 1)`<br>`sow`: `(16, 32, U, 0.001)` | 计算 GNSS Unix 时间：`315964800 + week * 604800 + sow - leap_seconds(18)` |
| **`801` (`0x321`)** | `gx, gy, gz`: `(0/20/40, 20, S, 0.01)` deg/s | **转车体前左上 (FLU) 弧度角速度**：<br>`wx = -gy * π/180`, `wy = gx * π/180`, `wz = gz * π/180` (rad/s) → `imu[0:3]` |
| **`802` (`0x322`)** | `ax, ay, az`: `(0/20/40, 20, S, 0.0001)` g | **转车体比力加速度**：<br>`ax_b = ay * 9.81`, `ay_b = -ax * 9.81`, `az_b = -az * 9.81` (m/s²) → `imu[3:6]` |
| **`803` (`0x323`)** | `system_state`: `(0, 8, U, 1)`<br>`sats_used`: `(8, 8, U, 1)` | `system_state == 4` 代表 RTK 固定解稳定；存入 `imu[9]`、`rtk[8:10]` |
| **`805` (`0x325`)** | `pos_alt`: `(0, 32, S, 0.001)` m | 海拔高度 (m) → `rtk[2]` |
| **`806` (`0x326`)** | `std_e, std_n, std_u`: `(0/20/40, 20, U, 1e-4)` m | 东/北向位置标准差 (m) → `rtk[6:8]` |
| **`807` (`0x327`)** | `ve, vn, vu, v_tot`: `(0/16/32/48, 16, S, 0.01)` | 东/北/天速度与合速度 (m/s) → `rtk[3:6]`, `localization[4]` |
| **`810` (`0x32A`)** | `heading`: `(0, 16, U, 0.01)` deg (北偏东顺时针)<br>`pitch, roll`: `(16/32, 16, S, 0.01)` deg | **姿态转车体坐标**（与 `can_parser_node.cpp` 一致）：<br>`body_roll = -pitch`, `body_pitch = roll` → `imu[6:9]`，触发一次 `imu` 入队 |
| **`813` (`0x32D`)** | `pos_lon`: `(0, 64, S, 1e-8)` deg | 经度 (°) → `rtk[1]` |
| **`814` (`0x32E`)** | `pos_lat`: `(0, 64, S, 1e-8)` deg | 纬度 (°) → `rtk[0]`，收齐经纬度后触发一次 `rtk` 与 `localization` 入队 |

**内置纯数学 `localization` 解算（复刻 `rtk.cpp`）**：
1. 由 `wgs84_to_utm(lat, lon)`（6 阶横轴墨卡托展开，精度 `< 1 mm`）解算 `(utm_easting, utm_northing)`；
2. 航向角转 ENU 标准偏航角（东向为 0，逆时针为正）：`pose_yaw = atan2(sin(-heading_rad + π/2), cos(-heading_rad + π/2))`；
3. 施加天线杆臂旋转与厂区高精地图原点偏移：
   - `map_x = utm_easting + offset_x * cos(pose_yaw) - offset_y * sin(pose_yaw) - world_x`
   - `map_y = utm_northing + offset_x * sin(pose_yaw) + offset_y * cos(pose_yaw) - world_y`
   - 新车默认：`world_origin_utm = [440340.0, 4152450.0, 0.0]`, `lever_arm_offset_m = [0.0, 0.0]`
   - 旧车默认：`world_origin_utm = [526733.0, 4316017.0, 0.0]`, `lever_arm_offset_m = [1.30, 0.60]`

---

### 3.3 相机与激光雷达双模采集 (`ros2_std_bridge.py` / `v4l2_camera.py`)

- **模式 A：`source: "ros2"`（默认，免主工程编译）**
  - 仅依赖系统 `/opt/ros/foxy` 自带的 `sensor_msgs/msg/{Image, CompressedImage, PointCloud2}`。
  - **DDS 与大包防丢配置**：默认强制使用 `rmw_cyclonedds_cpp`，`deploy/start_tool.sh` 与 `perception_launcher.py` 按 **`${MAIN_REPO_DIR}/ConfigFile/lidar_dds_config.xml` → `$HOME/lidar_dds_config.xml` → `/home/nvidia/lidar_dds_config.xml`** 顺序自动注入 `CYCLONEDDS_URI`（16MB UDP 缓冲配置）。
  - **动态 QoS 自适应**：每 3 秒通过 `get_publishers_info_by_topic()` 嗅探发布端可靠性策略（`BEST_EFFORT` 或 `RELIABLE`）并自动重建匹配订阅，彻底消除因 QoS 不一致导致的“有话题无数据”。
  - **防时钟未同步黑帧机制**：对比 `msg.header.stamp` 与本机 `time.time()`，偏差 `<= 0.5s` 时保留传感器硬件时间戳精度；若工控机离线未校时导致偏差 `> 0.5s`，自动回退至接收时刻 `time.time()`，确保与 SocketCAN 处于同一时间轴。
  - **惰性解码与点云向量化提取**：30Hz 图像回调仅存轻量指针，被 10Hz 对齐器选中的帧才执行色彩转换（支持 `rgb8`/`bgr8`/`rgba8`/`bgra8`/`mono8`/`yuyv`）与缩放；`PointCloud2` 采用 NumPy 结构化 `dtype` 零循环提取 `(N, 4) [x, y, z, intensity]`，滤除 `NaN/Inf` 并按 `max_points` 均匀降采样。
- **模式 B：`source: "v4l2"`（无 ROS 独立直采）**
  - 直接通过 OpenCV 打开 `device: "/dev/video0"` 等设备节点；当 `undistort: true` 且配置了 `intrinsics: [fx, fy, cx, cy]` 与 `dist_coeffs` 时，初始化预计算重映射表实时去畸变。

---

## 4. 多传感器时间对齐、接管回溯与自动分片机制

### 4.1 10Hz 时间对齐器 (`MultiSensorAligner`)

1. **槽位时间 (`slot_time`) 选择与严格单调锁**：
   - 优先读取主传感器（默认 `front_cam`）最新样本时间戳 `master_ts`。若满足 `master_ts > last_slot_t` 且帧间隔 `>= 0.4 * period_s`（10Hz 下为 40ms），则以 `master_ts` 作为当前对齐帧基准时刻。
   - 若主相机掉线或画面卡死（`master_ts` 不再增长），且开启 `fallback_to_clock: true`，自动无缝退化至系统时钟 `clock_now`（要求间隔 `>= 0.5 * period_s`），确保 `timestamps` **100% 严格单调递增**。
2. **三态匹配 (`new` / `hold` / `skip`) 与断线超时过期**：
   - 对每一路注册传感器，在环形缓冲区搜索 `|t_sample - slot_t| <= tolerance_ms` 的最近邻样本：
     - **`new`**：命中一个未被上一帧消费过的新样本（触发该样本的首次解码并缓存）。
     - **`hold`**：容差窗内命中了与上一帧相同的样本，或容差窗内无样本但允许保持（`allow_hold=True`，用于相机与底盘/惯导状态）且距上次有效样本未超过 **`max_hold_s`（默认 `1.0s`）**，直接零开销复用已解码缓存。
     - **`skip`**：传感器从未上线、不允许保持（如激光雷达默认 `allow_hold=False`，不伪造历史点云）、或断线已超过 `1.0s`——此时状态数组写入 `NaN`、激光雷达写入 `lidar_len = 0`、相机写入全黑占位帧（保证视频总帧数不变）。

### 4.2 人工接管与手动打标前后窗口回溯 (`DrivingContextTracker`)

VLA 与强化学习最有价值的数据往往集中在**人工接管前后数秒**。跟踪器在内存中维护轻量级帧级标签序列（`1 byte/field`），落盘时一次性写入 `data.zarr/context/*`：

- **自动接管检测 (`human_takeover`)**：当第 `k` 帧检测到 `drive_mode` 由上一帧的 `1 (Auto)` 变为 `0 (Manual)` 时：
  - 立即将历史窗口 `[max(0, k - W), k - 1]` 的 `takeover_flag` **回溯改写为 `1`**；
  - 同时将未来窗口 `[k, k + W]` 标记为激活态，后续到达的 `W` 帧自动置 `takeover_flag = 1`（默认 `takeover_window_seconds: 3.0`，10Hz 下 `W = 30` 帧，即接管前后共 6 秒片段全部高亮）。
- **操作员一键打标 (`manual_mark`)**：在控制台点击【打标重点异常】或调用 `POST /api/record/mark` 时，同样对当前帧前后 `[k - W, k + W]` 的 `manual_mark` 数组执行双向窗口置 `1`，并在 `events` 表记录备注原因。
- **驻车急停去误报**：仅在录制过程中 `e_stop` 或 `fault` 由 `0 → 1` 上升沿变化时记录对应事件；若车辆开录时即处于驻车急停状态（`e_stop = 1`），原始数值仍真实写入 `data.zarr/context/e_stop`，但不再对 Episode 误记 `急停 x1`。
- **无缝自动分片**：单集录制时长达到 `max_episode_seconds`（默认 `300s` = 5 分钟）时，主循环在 `<1ms` 内切换新 `ActiveEpisodeRecorder` 并调用 `aligner.reset_for_split()`（清零新包统计但保留短期 `hold` 连续性），旧包交由独立后台线程 `ep-finalizer` 异步完成视频封装、`faststart`、校验和入库，**分片边界零丢帧**。

---

## 5. Episode 数据字典与存储规范（算法训练侧必读）

每个完成的 Episode 在 `tools/agv_data_loop/data_store/episodes/` 下生成独立目录（录制中位于 `.recording_<id>` 隐藏目录，全部写完后原子 `rename` 转正）：

```text
<vehicle_id>_<YYYYMMDD_HHMMSS>_<seq>/
├── metadata.json                 # Episode 元数据、language_instruction、task_context、对齐统计与事件列表
├── calibration.json              # 当包标定快照（原生 1080p 内参 + 960x540 缩放内参、雷达到相机外参、门架连杆参数）
├── videos/
│   ├── front_cam.mp4             # 默认 960x540 MP4 (Jetson 优先 NVENC 硬编)，恰好 T 帧 @ 10fps (faststart)
│   ├── left_cam.mp4              # 恰好 T 帧，第 t 帧严格对应 timestamps[t]
│   └── right_cam.mp4             # 恰好 T 帧
├── keyframes/                    # 默认每 1.0s 抽取 1920x1080 原画关键帧，供棉包分割等小模型标注训练
│   ├── index.json                # 记录每张关键帧对应的对齐帧下标 frame_idx 与精确时间戳
│   └── front_cam/frame_000000.jpg
└── data.zarr/                    # 标准 Zarr v2 DirectoryStore
    ├── timestamps                # [T]      float64  对齐帧 Unix 时间戳（秒，严格递增）
    ├── chassis                   # [T, 5]   float32  底盘执行反馈（倒挡 speed_mps 带负号）
    ├── arm                       # [T, 6]   float32  货叉与夹抱臂执行反馈（含中心横移偏心量 lateral_shift_m）
    ├── action_cmd                # [T, 13]  float32  上位机线控指令（纯手动时全零且 wire_enable=0）
    ├── imu                       # [T, 10]  float32  车体系角速度/加速度/姿态角
    ├── rtk                       # [T, 10]  float32  GNSS 经纬高/速度/标准差/星数
    ├── localization              # [T, 5]   float32  厂区 Map 系定位位姿与速度
    ├── context/
    │   ├── drive_mode            # [T]      int8     -1:未知, 0:手动, 1:自动, 2:遥控
    │   ├── e_stop                # [T]      int8     0:正常, 1:急停按下
    │   ├── fault                 # [T]      int8     0:正常, 1:底盘故障码非零
    │   ├── takeover_flag         # [T]      int8     1:处于自动切手动接管前后 ±W 窗口内
    │   └── manual_mark           # [T]      int8     1:处于人工重点打标前后 ±W 窗口内
    ├── lidars/                   # 目录名与 profile 中启用的雷达名一致
    │   ├── front_lidar/
    │   │   ├── lidar_data        # [N_sum, 4] float16 (常规默认) / float32 (右上角开启【建图采集】时)
    │   │   └── lidar_len         # [T]        int32    每帧点云数量 N_t (sum(lidar_len) == N_sum)
    │   └── ...
    └── raw_streams/              # 【第2层：原生高频无损层】保留 50~210Hz 全量 CAN/惯导样本 (默认开启)
        ├── chassis/              # 底盘全量: timestamps [N_c], data [N_c, 5], context [N_c, 3]
        ├── arm/                  # 属具全量: timestamps [N_a], data [N_a, 6]
        ├── action_cmd/           # ~50Hz 线控指令全量: timestamps [N_u], data [N_u, 13]
        ├── imu/                  # ~100Hz 惯导全量: timestamps [N_i], data [N_i, 10]
        ├── rtk/                  # ~100Hz 卫导全量: timestamps [N_r], data [N_r, 10]
        └── localization/         # ~100Hz 定位全量: timestamps [N_l], data [N_l, 5]
```

### 5.1 数值向量逐列定义表

#### (1) `chassis` — `[T, 5] float32`
| 列下标 | 字段名 | 单位 | 说明 |
| :---: | :--- | :---: | :--- |
| `0` | `steering_deg` | `deg` | 转向轮反馈转角（度） |
| `1` | `speed_mps` | `m/s` | 底盘反馈纵向车速（**带符号**：`gear == 1` 倒挡为负，前进为正） |
| `2` | `throttle_pct` | `%` | 油门开度（协议未回传时为 `0.0`） |
| `3` | `brake_mpa` | `MPa` | 制动管路压力 |
| `4` | `gear` | `enum` | 实车挡位枚举：`0=P, 1=R(倒挡), 2=N, 3=D(前进)` |

#### (2) `arm` — `[T, 6] float32`
| 列下标 | 字段名 | 单位 | 说明 |
| :---: | :--- | :---: | :--- |
| `0` | `fork_height_m` | `m` | 货叉离地基准高度（已扣除 330mm 轮半径补偿） |
| `1` | `pitch_raw` | `raw` | 门架俯仰油缸位移传感器原始值（配合 `calibration.json` 中 `arm_kinematics` 解算动态倾角） |
| `2` | `clamp_width_m` | `m` | 夹抱臂当前总开度（已含基础宽度 670mm / 610mm） |
| `3` | `lateral_shift_m` | `m` | 夹具几何中心横移偏心量（新车由 `0.5 * (right_travel_m - left_travel_m)` 算出，旧车由 `0x206` 直接上报） |
| `4` | `left_travel_m` | `m` | 左夹臂位移传感器行程 |
| `5` | `right_travel_m` | `m` | 右夹臂位移传感器行程 |

#### (3) `action_cmd` — `[T, 13] float32`
| 列下标 | 字段名 | 单位 | 说明 |
| :---: | :--- | :---: | :--- |
| `0` | `target_steering_deg` | `deg` | 线控下发目标转角 |
| `1` | `target_speed_mps` | `m/s` | 线控下发目标车速（`target_gear == 1` 倒挡为负） |
| `2` | `target_brake_mpa` | `MPa` | 旧车 `0x210` Byte6 主动制动行程换算压力（新车为 `0.0`） |
| `3` | `target_gear` | `enum` | 目标挡位：`0=P, 1=R, 2=N, 3=D` |
| `4..5` | `fork_mode, target_fork_height_m` | `enum, m` | 货叉升降控制模式（`0` 不控 / `1` 空叉 / `2` 抬货 / `3` 放货）与目标高度 |
| `6..7` | `tilt_mode, target_tilt_raw` | `enum, raw` | 俯仰控制模式与目标传感器值 |
| `8..9` | `clamp_mode, target_clamp_width_m` | `enum, m` | 夹抱模式与目标总夹宽（已加回 670mm / 610mm 基础开度） |
| `10..11` | `lateral_mode, target_lateral_m` | `enum, m` | 横移模式与目标值（**注：新车 `0x230` 底层定义为右侧传感器目标行程 `right_travel_m`**） |
| `12` | `wire_enable` | `0 / 1` | `1.0` 表示当前帧存在有效上位机线控报文；纯人工拨杆采集或线控离线时为 `0.0` |

#### (3) `imu` — `[T, 10] float32`（车体前左上 FLU 坐标系）
| 列下标 | 字段名 | 单位 | 说明 |
| :---: | :--- | :---: | :--- |
| `0..2` | `wx, wy, wz` | `rad/s` | 车体三轴角速度 |
| `3..5` | `ax, ay, az` | `m/s²` | 车体三轴线加速度（含重力分量，静止平地 `az ≈ +9.81`） |
| `6..8` | `roll, pitch, heading` | `deg` | 车体横滚角、俯仰角（度）与北偏东顺时针航向角 `[0, 360)` |
| `9` | `ins_status` | `enum` | 华测 `system_state`（`4.0` 为固定解稳定） |

#### (4) `rtk` — `[T, 10] float32` 与 `localization` — `[T, 5] float32`
- **`rtk[0..9]`**：`[lat_deg, lon_deg, alt_m, vel_e_mps, vel_n_mps, vel_u_mps, std_e_m, std_n_m, sats_used, gnss_status]`
- **`localization[0..4]`**：`[map_x_m, map_y_m, map_z_m, yaw_deg, speed_mps]`（其中 `yaw_deg` 为 ENU 坐标系偏航角 `[-180, 180]`，东为 `0°`、北为 `+90°`）

### 5.2 训练侧 Python 读取代码示例

```python
import json
from pathlib import Path
import numpy as np
import zarr
import cv2

ep_dir = Path("data_store/episodes/clamp_agv_new_01_20261116_173000_001")
meta = json.loads((ep_dir / "metadata.json").read_text(encoding="utf-8"))
root = zarr.open(str(ep_dir / "data.zarr"), mode="r")

timestamps = root["timestamps"][:]               # (T,) float64
chassis = root["chassis"][:]                     # (T, 5) float32
arm = root["arm"][:]                             # (T, 6) float32
takeover = root["context/takeover_flag"][:]      # (T,) int8

# 1. 按 CSR 前缀和切片读取任意第 t 帧的变长激光雷达点云 (N_t, 4)
lidar_len = root["lidars/main_lidar/lidar_len"][:]
lidar_data = root["lidars/main_lidar/lidar_data"]
lidar_offsets = np.concatenate([[0], np.cumsum(lidar_len)])

t = 10
pts_t = lidar_data[lidar_offsets[t] : lidar_offsets[t + 1]]  # shape: (N_t, 4) [x, y, z, intensity]

# 2. 读取对应第 t 帧的相机图像 (视频与 timestamps 严格 1:1 锁步)
cap = cv2.VideoCapture(str(ep_dir / "videos" / "front_cam.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, t)
ok, bgr_t = cap.read()
cap.release()

# 3. 若需做点云去畸变 / 动力学分析，读取第2层原生高频流 (100~210Hz 无损)
imu_raw_ts = root["raw_streams/imu/timestamps"][:]     # (N_i,) float64
imu_raw    = root["raw_streams/imu/data"][:]           # (N_i, 10) float32
chassis_raw_ctx = root["raw_streams/chassis/context"][:]  # (N_c, 3) int8 [drive_mode, e_stop, fault]
```

> 若在未安装 `zarr` 的轻量环境检查数据，可直接运行：`PYTHONPATH=src python3 scripts/read_episode_demo.py <episode_dir> --frame 10`。

### 5.3 Zarr 点云按需导出标准 PCD (`export_to_pcd.py`)

训练/存储阶段推荐保持 `Zarr v2`（压缩体积小、连续读取快）；需要接入 PCL / CloudCompare / 传统点云标注工具时，可使用内置工具按需无损导出标准 `.pcd`（PCD v0.7，`FIELDS x y z intensity`）：

```bash
# 导出指定 Episode 全部启用的雷达前 10 帧为 binary .pcd（默认输出到 <episode_dir>/pcd_export）
PYTHONPATH=tools/agv_data_loop/src python3 tools/agv_data_loop/scripts/export_to_pcd.py \
  tools/agv_data_loop/data_store/episodes/<episode_id> \
  --lidar all --frames 0:10 --format binary

# 导出单路雷达全部帧为 ASCII 格式到指定目录
PYTHONPATH=tools/agv_data_loop/src python3 tools/agv_data_loop/scripts/export_to_pcd.py \
  <episode_dir> --lidar front_lidar --frames all --format ascii --out-dir ./pcd_out
```

### 5.4 5 维 VLA 门架独立横移关节 (`PrismaticJoint`) 与实车对齐注意事项

实车夹抱属具并没有单独增设一根独立的横移导轨传感器，而是通过左右两根夹臂液压缸一伸一缩联动实现横移。在仿真中为门架添加独立 `PrismaticJoint` 训练 5 维 VLA（`[speed, steer, fork_height, clamp_width, lateral_shift]`）并与实车数采/部署对齐时，需注意以下两点：

1. **统一用「中心偏心量 $\Delta y$」作为 VLA 的第 5 维，上车下发时做一行线性换算**
   - 仿真里门架横移关节自然定义为中心偏移 $\Delta y \in [-0.15, +0.15]\text{ m}$，这与数采 `data.zarr/arm[:, 3]`（`lateral_shift_m`）的物理定义一致。
   - 但**新车 CAN `0x230`**（对应 `/fork_control.lateral_position`，见主工程 `ForkControl.msg` 与 `planning_manager_node.cpp`）底层接收的是 **「右侧位移传感器目标行程 `right_travel`」**，而非中心偏移 $\Delta y$。
   - 二者之间的换算公式严格线性可逆：
     $$\text{target\_right\_travel\_m} = \frac{\text{left\_travel\_m} + \text{right\_travel\_m}}{2} + \Delta y$$
   - **离线提取训练标签时**：
     - 人工示范段（`action_cmd[t, 12] == 0`）：直接取未来帧 `arm[t + k, 3]`（`lateral_shift_m`）作为第 5 维动作标签；
     - 自动线控段（`action_cmd[t, 12] == 1`）：若横移激活（`action_cmd[t, 10] != 0`），用 `action_cmd[t, 11] - 0.5 * (arm[t, 4] + arm[t, 5])` 即可还原为中心偏心目标 $\Delta y$；未激活时取当前 `arm[t, 3]`。
   - **模型上实车推理部署时**：将 VLA 输出的第 5 维 $\Delta y$ 代入上式换算为 `right_travel_mm`（毫米）下发给 `/fork_control`（或直接写 `0x230`），即可与仿真中的独立横移关节一一对应。

2. **仿真横移关节限位建议按“抱单包工况”设为 `±0.15 m`（或 `±0.20 m`）**
   - 实车受单侧传感器行程 `0 ~ 790 mm` 物理约束：当竖抱 `1.40 m` 宽棉包时，`L + R ≈ 1400 - 670 = 730 mm`（居中时 `L ≈ R ≈ 365 mm`），物理最大可横移余量约为 `±365 mm`；只有在空叉完全缩死到底（`L = R = 0`）时才无法横移。窄缝插包作业全程抱着棉包，将仿真 `PrismaticJoint` 限位在 `±0.15 m`（或 `±0.20 m`）完全处于实车液压行程安全区内。

---

## 6. 完整性校验、SQLite 数据库与双通道断点续传

### 6.1 六维落盘硬校验 (`validator.py`)

每个 Episode 关闭后立即自动执行 `validate_episode()`，**全部通过才标记为 `VALID` 并进入 `PENDING` 待上传队列**（任一失败标为 `INVALID` / `SKIPPED`，绝不把脏数据传上云端）：
1. `metadata.json` 存在且 `num_frames = T > 0`；
2. `data.zarr/timestamps` 形状为 `(T,)`、无 `NaN/Inf`，且 `np.diff(ts) > 0` 严格单调递增；
3. 所有已启用状态数组（`chassis`/`arm`/`imu`/`rtk`/`localization`）首维严格等于 `T`；
4. `context/*` 五个上下文标签数组形状严格等于 `(T,)`；
5. 每路启用雷达满足 `len(lidar_len) == T` 且 `sum(lidar_len) == lidar_data.shape[0]`；
6. 每路启用相机 MP4 编码器无报错、`moov` 原子位于 `mdat` 之前（`faststart == True`），且容器 `stsz` 采样帧数严格等于 `T`；
7. 若存在 `data.zarr/raw_streams/`，逐一校验各高频通道 `timestamps` 单调非减与 `data`/`context` 维度、条数一致。

### 6.2 SQLite 本地目录库 (`data_store/catalog.db`)

- 包含 `episodes` 主表与 `events` 事件明细表（开启 `WAL` 日志模式，支持高并发读写）。
- **断电自愈**：进程启动时自动扫描因断电卡在 `UPLOADING` 的记录并重置回 `PENDING`。
- **价值优先调度**：后台上传领取任务时按 `(has_takeover + manual_mark_count + e_stop_count) DESC, start_time ASC` 排序——**包含人工接管、急停或手动打标的高价值片段永远优先上传**。
- **指数退避与禁删锁**：网络异常上传失败时自动按 `min(60, 2^retries)` 秒退避重试（Web 手动点【上传】则立即插队重试）；处于 `UPLOADING` 状态的记录禁止删除（返回 `409 Conflict`），防止文件句柄竞态。
- **磁盘水位线自动 GC**：每次上传成功后检查磁盘占用率是否超过 `max_disk_usage_pct`（默认 `85%`）。超限时按时间从旧到新清理**已上传 (`UPLOADED`)** 的本地目录（SQLite 元数据保留并标记 `local_deleted=1`）；默认开启 `protect_important_on_gc: true`，自动保护含接管/打标的重点本地数据不被清理。

### 6.3 双模式上传驱动 (`uploader/`)

根据 `target_url` 前缀自动路由（可在 Web 界面随时热切换）：

1. **外接移动硬盘 / U 盘 / NAS 挂载目录 (`file:///media/usb/agv_episodes` 或本地路径)**
   - 先拷贝至 `<dest>/<vehicle_id>/.<episode_id>.partial` 临时目录，边拷贝边计算每个文件的 SHA256 写入 `SHA256SUMS.txt`，全部完成后通过 `os.replace` 原子转正，杜绝拔盘产生半截残缺目录。
2. **自建 HTTP 分片断点续传服务 (`http://60.28.24.166:9089`)**
   - 兼容主工程 `ConfigFile/yaml/cloud_uploader.yaml` 接口契约：
     1. 将 Episode 打包为确定性归档 `.upload_cache/<episode_id>.tar` 并计算整包 SHA256 (`file_hash`)；
     2. `GET /file/upload/status/{file_hash}` 查询服务端已收到的分片下标集合 `uploaded_chunks`（若已合并则秒传跳过）；
     3. 对缺失分片（默认 `10 MB/片`）调用 `POST /file/upload/chunk`（`multipart/form-data`，携带 `file_hash`、`chunk_hash`、`chunk_index`、`total_chunks`、`total_size`、`file_name`、`vehicle_id`、`vin` 及二进制 `file`），单分片内置 3 次瞬时重试与 `>=180s` 弱网长超时；
     4. 全部分片完成后调用 `POST /file/upload/merge` 触发服务端合并，成功后自动清理本地 `.tar` 缓存包。
   - 如配置了 `rsa_private_key_path`（PEM 私钥），请求头自动附带 `X-Timestamp` 与 `X-Signature`（PKCS#1 v1.5 SHA256 签名）。

---

## 7. 部署、驱动编译、CAN 拉起与启动详解

### 7.1 域控一键生成桌面应用（供采集师傅单点使用）

工程师在车载 Jetson 域控只需部署一次：

```bash
cd agv_data_loop

# 新车域控一键安装（若本机尚无驱动编译产物，可追加 --build-drivers）
bash deploy/install_jetson.sh --profile clamp_newcar --enable-service

# 旧车域控一键安装
bash deploy/install_jetson.sh --profile clamp_oldcar --enable-service
```

安装完成后自动配好三件事：
1. **桌面单点应用**：在桌面生成已授信图标 **【夹抱车数据采集】**（无终端黑框，以无地址栏独立应用窗口打开极简大按钮界面；右上角保留【工程师设置】切换入口）。
2. **免密自动拉起 CAN**：自动写入 `/etc/sudoers.d/agv-data-loop-can`，无需采集师傅输入密码。
3. **传感器自动检测与自启动**：每次打开应用、后台服务启动或点击【开始采集】前，程序自动检查所需 CAN 网卡及相机/雷达 ROS2 驱动是否已在运行——已在运行则保持不动，未运行则自动拉起。

若需手动在命令行调试：
```bash
bash deploy/can_up.sh --profile clamp_newcar
bash deploy/start_drivers.sh start --profile clamp_newcar
bash start.sh --profile clamp_newcar
```

### 7.2 任意电脑全链路仿真启动 (`--sim`)

无需实车、无需 CAN 卡、无需安装 ROS2：

```bash
# Linux / macOS
bash start.sh --profile demo_sim --sim
```

```bat
:: Windows CMD（在 agv_data_loop 目录直接运行，或双击 start.bat）
start.bat
:: 或手动指定车型配置仿真（如模拟新车 3相机+5雷达）
start.bat --profile clamp_newcar --sim --open-browser
```

```powershell
# Windows PowerShell
.\start.bat --profile demo_sim --sim --open-browser
```

### 7.3 启动脚本与 CLI 命令行参数一览

| 命令 / 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--background` | `False` | 后台 `nohup` 启动并校验 `/api/status` 就绪，与防重检测配合实现幂等拉起 |
| `--with-can` | `False` | 启动前自动调用 `deploy/can_up.sh` 按当前 `profile` 拉起所需 CAN 网卡 |
| `--with-drivers` | `False` | 启动时自动拉起当前 `profile` 所需的相机与激光雷达 ROS2 驱动 |
| `--profile <name_or_yaml>` | `clamp_newcar` (或 `AGV_PROFILE`) | 车型配置名（`clamp_newcar` / `clamp_oldcar` / `demo_sim`）或自定义 `.yaml` 路径 |
| `--sim` | `False` | 强制开启全链路仿真模式（注入合成二进制 CAN 帧、相机与点云） |
| `--host <ip>` | 读取 YAML (`0.0.0.0`) | Web 控制台监听地址（仅限本机访问可传 `127.0.0.1`） |
| `--port <port>` | `8088` | Web 控制台 HTTP 端口（若目标端口已有本工具实例运行，自动跳过重复启动并返回 `0`） |
| `--storage-dir <dir>` | `./data_store` | 覆盖本地 Episode 与 `catalog.db` 存储根目录 |
| `--target-url <url>` | 读取 YAML | 覆盖初始上传地址（`http://...` 或 `file://...`） |
| `--auto-record` | `False` | 进程启动后立即进入录制状态（适合无人值守随车自启） |
| `--open-browser` | `False` | 启动后自动调用系统浏览器打开控制台页面 |

独立离线校验与抽样查看命令：
```bash
PYTHONPATH=src python3 scripts/read_episode_demo.py <episode_dir>
# 若已执行 pip install -e .，也可直接调用：
agv-loop-validate <episode_dir>
```

### 7.4 配置热保存说明 (`configs/runtime_<profile>.json`)

操作员在 Web 界面修改**上传目标地址、是否自动上传、车辆编号、带宽限速**并点击【保存配置】后，配置会原子写入 `configs/runtime_<profile>.json`（已被 `.gitignore` 忽略），下次重启自动生效，且不会污染版本库里的基准 YAML。

---

## 8. Web 控制台操作与外部调用 REST API

除了人工在浏览器点击操作外，车端任务调度程序、RViz 插件或测试脚本也可以直接通过 HTTP JSON 接口控制录制闭环：

| 方法 & 路径 | 请求体示例 | 功能说明 |
| :--- | :--- | :--- |
| `GET /api/status` | - | 获取当前录制状态、帧数、各传感器在线状态、CAN/驱动状态、磁盘空间与上传速率 |
| `POST /api/record/start` | `{"note": "pallet_task_01"}` | 立即开始新 Episode 采集（幂等，已在采集中则返回当前 `episode_id`） |
| `POST /api/record/stop` | `{}` | 停止采集，等待 Zarr/MP4 刷盘、`faststart`、完整性校验并写入 SQLite 后返回完整结果 |
| `POST /api/record/mark` | `{"note": "narrow_aisle"}` | 在当前录制帧触发手动重点打标（前后 `±window` 秒 `manual_mark` 置 `1`） |
| `GET /api/can/status` | - | 查询当前车型所需 CAN 通道的物理存在性、UP 状态与波特率 |
| `POST /api/can/up` | `{}` | 非破坏式拉起未处于 UP 状态的 CAN 通道（免密 sudo 环境直接生效，需密码时返回终端命令提示） |
| `POST /api/perception/start` | `{"workspace_dir": ""}` | 优先定位内置 `./driver_ws`（未编译时回退车端已有工作空间），按需拉起雷达/相机驱动 |
| `POST /api/perception/stop` | `{}` | 停止由本工作台托管拉起的 ROS2 感知驱动子进程 |
| `GET /api/settings` | - | 查询当前生效的车辆编号、上传地址、预设列表与磁盘阈值 |
| `POST /api/settings` | `{"target_url": "file:///media/usb", "auto_upload": true}` | 热更新上传目标地址、自动上传开关、限速 `bandwidth_limit_mbps` 等配置并持久化 |
| `POST /api/upload/test` | `{"target_url": "http://60.28.24.166:9089"}` | 测试目标目录可写性（返回剩余空间）或 HTTP 断点续传服务连通性 |
| `POST /api/upload/pause` | `{"paused": true}` | 暂停 (`true`) 或恢复 (`false`) 后台上传队列 |
| `GET /api/episodes` | Query: `?upload_status=PENDING&only_important=1` | 分页筛选本地 SQLite 数据库中的 Episode 列表 |
| `GET /api/episodes/<id>` | - | 查询指定 Episode 详情及其包含的所有接管/打标/急停事件时间戳列表 |
| `POST /api/episodes/<id>/upload` | `{}` | 手动将该 Episode 重置并插队立即上传 |
| `POST /api/episodes/<id>/labels` | `{"tags": ["棉包取放"], "operator_note": "...", "clear_e_stop": true}` | 修改指定 Episode 的自定义标签与备注，或清除误触发的急停/打标/接管事件计数，并同步更新 `metadata.json` |
| `DELETE /api/episodes/<id>` | - | 删除本地 Episode 文件及数据库记录（若正在 `UPLOADING` 会返回 `409` 保护） |
| `GET /api/cameras/config` | - | 查询全部相机通道的启用状态、采集源（`v4l2`/`ros2`/`mock_black`/`disabled`）、设备号、话题与在线健康状态 |
| `POST /api/cameras/config` | `{"cameras": [{"name": "left_cam", "enabled": true, "source": "v4l2", "device": "/dev/video1"}]}` | 热切换单路或多路相机配置（支持增减相机、切换 V4L2/ROS2/全黑占位/停用、自动回退主时钟并持久化；录制中返回 `409`） |
| `POST /api/cameras/probe` | `{"auto_apply": true, "fallback_mode": "mock_black"}` | 并行探测 `/dev/video0~7` 实拍画面（自动剔除 GMSL2 纯绿无信号口）与活跃 ROS2 话题，可选一键自动绑定 |
| `GET /api/cameras/<name>/preview.png` | - | 获取指定相机的实时低开销 PNG 预览帧 |

---

## 9. 开发测试、二次扩展与常见问题排查

### 9.1 运行全量自动化测试

```bash
cd agv_data_loop
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 9.2 实车常见问题排查 (FAQ)

1. **Web 界面上 `chassis` / `imu` / `rtk` 显示“离线”？**
   - 执行 `bash deploy/can_up.sh --status --profile clamp_newcar`（旧车传 `clamp_oldcar`）检查网卡状态；如未拉起，执行 `bash deploy/can_up.sh --profile clamp_newcar`（新车默认底盘 `can1@500k` + 惯导 `can2@250k`，旧车默认底盘 `can0@500k` + 惯导 `can1@250k`）。
2. **`ros2 topic list` 能看到相机/雷达话题，但 Web 界面相机/雷达显示“离线”？**
   - 检查实车感知节点使用的 DDS 中间件：本包默认使用 `rmw_cyclonedds_cpp` 并自动挂载 `configs/dds/lidar_dds_config.xml`；若现场外部节点使用的是 `rmw_fastrtps_cpp`，将对应 `configs/profiles/*.yaml` 顶部的 `ros2_rmw` 改为 `"rmw_fastrtps_cpp"` 重启即可互通。
3. **不想开 ROS2 相机节点，想直接读工控机 `/dev/video*` 相机，或当前只接了 1~2 个相机？**
   - 直接在 Web 控制台【工程师设置】的 **相机通道灵活配置** 面板点击【探测并自动匹配已接相机】（会自动识别真实画面口并过滤未接 GMSL2 的纯绿死图），或手动为每路相机热切换 `V4L2 直采` / `ROS2 话题` / `全黑占位 (保三目)` / `停用`，修改即时生效并自动保存到 `runtime_<profile>.json`，无需重启服务。
4. **如何接入全新车型或增减相机/雷达？**
   - 在 `configs/profiles/` 下复制一份 YAML，按实际车况增删 `cameras` / `lidars` 列表项（或将某路传感器设为 `enabled: false`）；若底盘使用标准 `.dbc`，将文件放入 `configs/dbc/` 并设置 `protocol: "dbc"`、`dbc_path: "your_vehicle.dbc"` 即可。
