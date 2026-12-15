# 机器人智能与感知课程项目

课程期末项目要求机器人自主完成导航、方块抓取与放置，以及交通标志和信号灯识别。演示路线为：从起点出发 → 经过停车标志 → 在 Pick 区取方块 → 通过红绿灯路段 → 在 Place 区放置方块 → 进入 Park 区 → 返回起点。

## 课程要求与评分

| 模块 | 基础分 | 加分 |
| --- | --- | --- |
| 抓取与放置 | 32 分，从固定姿态抓取方块并放到目标区 | +10 分，从指定区域内的随机姿态抓取并放置 |
| 自主导航 | 28 分，在固定障碍物地图上自主导航 | +10 分，在随机放置障碍物的地图上自主导航 |
| 视觉检测 | 10 分，通过相机识别停车标志和红绿灯，机器人遇停车标志或红灯停车，绿灯亮后继续通行 | +5 分，使用 YOLO 检测停车标志和交通灯 |
| 系统分析 | — | 最高 +5 分。性能优化与标定对齐任选一项得 3 分，两项均完成得 5 分 |
| **合计** | **70 分** | **最高 30 分** |

第 15 周进行现场演示。每组一次正式运行，基础项和加分项使用同一套代码在同一轮检查。首次失败且时间允许时可重试一次。

系统分析报告需使用小组实测数据并配图，最多两页，按课程要求于 **12 月 14 日 23:59** 前通过 QQ 私信提交给助教。性能优化项需比较优化前后的检测延迟与 NUC CPU 占用。标定对齐项包括相机与激光雷达时间戳对齐，以及手眼标定自动化。

## 当前仓库进度

PX100 当前主要入口为 [simple_pick.py](px100_control/simple_pick.py) 与 [simple_release.py](px100_control/simple_release.py)。抓取已在现场成功，放置支持指定毫米 X/Y、张爪并回 HOME。夹爪统一使用 position 目标，张开 1.36 rad、闭合 0.7 rad。函数调用、参数、模式兼容说明与全部 Python 文件索引见 [PX100 使用说明](px100_control/README.md)。

仓库目前包含 ROS 2 视觉识别节点和相机启动脚本。节点用 YOLO11n 识别停车标志，用 168 张图微调的 YOLO11n 定位交通灯，并在灯框内用 OpenCV 和 HSV 判定红绿灯。识别到状态变化时，节点在终端打印事件、追加写入 `yolo_detect/traffic_events.log`，并通过 `/traffic_guard/state` 发布 `std_msgs/msg/String` 消息。

课程演示还需接入底盘控制，用识别状态触发停车和恢复通行，并将自主导航与现有 PX100 抓取、放置入口集成。系统分析的实测结果待补充。

| 路径 | 用途 |
| --- | --- |
| [`yolo_detect/traffic_guard.py`](yolo_detect/traffic_guard.py) | ROS 2 识别节点、事件发布与状态逻辑自测 |
| [`yolo_detect/yolo11n.pt`](yolo_detect/yolo11n.pt) | 停车标志检测使用的模型权重 |
| [`yolo_detect/yolo11n_traffic_light.pt`](yolo_detect/yolo11n_traffic_light.pt) | 交通灯检测使用的 168 张图微调权重 |
| [`yolo_detect/run_camera.sh`](yolo_detect/run_camera.sh) | 启停 RealSense D435i 彩色图像流 |
| [`yolo_detect/run_guard.sh`](yolo_detect/run_guard.sh) | 配置 ROS 2 环境并启动识别节点 |

## YOLO11n 交通灯微调进展

最新模型从 YOLO11n 预训练权重开始微调 60 轮，输入尺寸为 640，检测单一类别 `traffic_light`。全部 168 张图片都用于训练，其中 146 张含灯具，22 张是使用空标签的无灯负样本。发布第 60 轮的权重。此次训练未划分独立验证集或测试集。

仓库中的 [检测演示视频](yolo-train/traffic_light_detection_conf050.mp4) 来自 75 张图训练的早期模型。

[训练脚本](yolo-train/train_traffic_light_yolo11.py) · [168 张图 YOLO 数据集](yolo-train/traffic_light_yolo_export_168.zip) · [全量训练权重](yolo-train/yolo11n_traffic_light_all_train.pt)

数据集通过 Git LFS 存储。安装 Git LFS 后，在仓库根目录运行以下命令下载数据并训练。

    git lfs pull --include="yolo-train/traffic_light_yolo_export_168.zip"

```bash
python yolo-train/train_traffic_light_yolo11.py yolo-train/traffic_light_yolo_export_168.zip --weights yolo_detect/yolo11n.pt --all-train --epochs 60 --confidence 0.50
```

## 运行视觉识别

需要 Linux、ROS 2 Humble，以及当前 Python 环境中的 `rclpy`、`cv_bridge`、`sensor_msgs`、`std_msgs`、OpenCV、NumPy 和 Ultralytics。使用仓库内的相机启动脚本时，还需要 RealSense D435i 和 `realsense2_camera`，脚本会加载 `~/ros2_ws/install/setup.bash`。

在仓库根目录运行无相机自测。它检查颜色分类和状态切换逻辑。

```bash
cd yolo_detect
GUARD_CPUS=all ./run_guard.sh --selftest
```

连接 D435i 后，在同一目录下启动相机和识别节点。若已有节点在发布默认彩色图像话题，可直接启动识别节点。

```bash
./run_camera.sh start
GUARD_CPUS=all ./run_guard.sh
```

识别节点默认订阅 `/camera/camera/color/image_raw`，可用 `--image-topic` 指定其他图像话题。两个脚本按默认配置使用 ROS 域 `23`。在另一个终端可查看图像帧率和识别事件。

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=23
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 topic hz /camera/camera/color/image_raw
ros2 topic echo /traffic_guard/state
```

启动识别并收到第一帧后，节点会自动将带检测框的 MP4 保存到 `yolo_detect/recordings/`。用 `--no-record` 关闭录像，或用 `--record 文件名.mp4` 设置输出路径。用 `Ctrl+C` 结束录像和识别，再用 `./run_camera.sh stop` 停止由脚本启动的相机。省略 `GUARD_CPUS=all` 时，启动脚本默认将识别进程绑定到 CPU 6、7。可通过 `--process-fps 3` 限制每秒处理的帧数，用 `--verbose` 查看定期识别摘要，或用 `--frames 300` 在处理 300 帧后退出。
