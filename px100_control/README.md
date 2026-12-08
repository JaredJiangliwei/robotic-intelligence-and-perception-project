# PX100 抓取与放置

当前主要入口为 [simple_pick.py](simple_pick.py)、[simple_release.py](simple_release.py) 和 [gripper_angles.py](gripper_angles.py)。抓取流程已在现场成功，后续维护从这三个文件开始。

**运行**

相机和 PX100 驱动需要已启动，RealSense 需要开启彩色、深度与深度对齐。使用原有 ROS 2 Humble 和 Interbotix Python 环境。三个文件放在同一目录，需要 rclpy、sensor_msgs、interbotix_xs_msgs、cv_bridge、message_filters、带 ArUco 的 OpenCV、NumPy。放置程序只需要机械臂驱动。

默认 ROS_DOMAIN_ID 为 23，程序会保留终端已经设置的域值。机器人目录如下。

```bash
export ROS_DOMAIN_ID=23
cd ~/jlwbb_ws/src/px100_control/px100_control
python3 simple_pick.py
# 放置时运行
python3 simple_release.py
```

**抓取入口与函数**

`simple_pick.main()` 负责读取目标、创建自己的 bot 并完成抓取。当前尚未提供 `pick(bot, x, y)` 形式的接口。

动作顺序为 `TILT_DOWN → TILT_PRE → PRE → 单独转底座对准目标 → 张爪 → 抓取位置 → 闭爪 → 同向退回 PRE → 底座转回中间 → TILT_PRE → TILT_DOWN → HOME`。底座在 PRE 姿态下先旋转，避免转向和接近同时发生时扫到物块。

| 函数 | 输入 | 返回与作用 |
| --- | --- | --- |
| `read_camera()` | 已运行的相机话题 | 返回 NumPy 三维相机坐标，单位 mm |
| `move(bot, joints, name)` | 已有 bot、四关节目标 rad、日志名称 | 按约 0.05 秒小步平滑移动，发送完后返回 None |
| `main()` | 无参数 | 执行抓取并返回 None，失败抛异常并清理自己的连接 |

相机使用 DICT_4X4_50，寻找唯一的 MARKER_ID。中心 5×5 深度区域至少五个值有效。两秒内收集五个坐标，各轴极差小于 10 mm 后取中位数；15 秒仍无稳定结果时退出。

```text
/camera/camera/color/image_raw
/camera/camera/aligned_depth_to_color/image_raw
/camera/camera/color/camera_info
```

坐标系要求 camera_color_optical_frame。16UC1 深度按 RealSense ROS 的毫米解释，32FC1 按米换算。相机内参与畸变参数来自 CameraInfo，支持常见 plumb_bob/rational_polynomial 模型。

基座目标公式为 `target_mm = R @ camera_mm + T_MM + OFFSET_MM`。常调参数在文件开头。

```python
R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
T_MM = np.array([-46.5, 35.0, 327.3])
OFFSET_MM = np.array([0.0, 0.0, 0.0])
SPEED_DEG_S = 16.0
```

相机光学轴为 X 向右、Y 向下、Z 向前。上述 R 将相机 +Z 映射为基座 +X、相机 +X 映射为基座 -Y、相机 +Y 映射为基座 -Z。T_MM 是相机原点在基座系的位置，属于当前安装的近似外参；OFFSET_MM 是额外的基座 XYZ 毫米补偿。

抓姿优先爪尖朝下，SDK pitch 从 +90° 向 -90° 搜索，每步 5°。打印的抓取仰角与 SDK pitch 符号相反。roll=0，yaw 由四轴 SDK 根据 atan2(y, x) 自动确定。SDK 的 XYZ 使用米，角度使用弧度。

其他程序可以导入完整抓取入口。

```python
from simple_pick import main as pick

pick()
```

这个入口管理相机默认 ROS context 的初始化与关闭，并创建、关闭自己的 bot。适合独立调用。已有 ROS 节点或 bot 的程序，需要先处理 context 和连接生命周期再集成，避免重复初始化。一次完整流程使用单个控制程序。

**放置函数与外部调用**

`simple_release.py` 遍历可达放置姿态，等待放置移动计划时间后张爪，再返回自定义 HOME，夹爪保持张开。当前回 HOME 为直接关节运动，尚未加入抬升退让或障碍物规划。

| 函数 | 参数 | 连接管理 |
| --- | --- | --- |
| `release_at(x_mm, y_mm)` | 基座 X/Y，单位 mm | 创建并关闭自己的 bot |
| `release_the_cube(bot, x_mm, y_mm)` | 已有 bot、基座 X/Y，单位 mm | 调用方创建并关闭 bot |

两个函数完成放置与返回的指令流程后返回 True。找不到解、放置移动被拒绝或回 HOME 被拒绝时返回 False。驱动、模式服务等异常会抛给调用方。回 HOME 被拒绝时，物块可能已经释放。

只传 X/Y 的示例，文件需要与调用程序在同一目录或可被 Python 导入。

```python
from simple_release import release_at

success = release_at(200, 100)
print("放置及返回指令结果", success)
```

已有 bot 时复用连接。

```python
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from simple_release import release_the_cube

bot = InterbotixManipulatorXS("px100", "arm", None)
try:
    success = release_the_cube(bot, 200, 100)
    print("放置及返回指令结果", success)
finally:
    bot.shutdown()
```

放置的常调参数在 simple_release.py 开头。

```python
Z_M = 0.1            # EE 放置高度，单位米
MOVE_SECONDS = 5.0  # 关节运动计划时间，单位秒
HOME_JOINTS = [-0.0445, -0.2991, 0.7409, 1.0661]  # rad
```

直接运行文件时，X/Y 示例值在 main() 内，当前为 200、100 mm。外部调用时以传入值为准。放置搜索的 SDK pitch 从 +90° 到 -90°，步长为 1°，yaw 自动指向目标。

**夹爪 position 接口**

张开与闭合角度只修改 gripper_angles.py 开头两个常量，保存后重新运行调用程序。

```python
OPEN_ANGLE = 1.36
CLOSE_ANGLE = 0.7
```

这里是夹爪电机角度，单位 rad。JointState 中左右夹指的 position 使用米，两者不要混用。

```python
from gripper_angles import set_position_mode, open_gripper, close_gripper

set_position_mode(bot)
open_gripper(bot)
close_gripper(bot)
```

set_position_mode 使用驱动服务切到 position 并确认 Operating_Mode=3，设置 1000 ms 运动、250 ms 加减速时间。两个角度函数直接发布 JointSingleCommand，等待 1.2 秒后返回 None，电机保持最后位置目标。pick 和 release 已调用模式设置。

创建 bot 使用 `InterbotixManipulatorXS("px100", "arm", None)`，第三个参数 None 跳过仅支持 PWM/current 的官方夹爪模块，夹爪位置命令通过 bot.core 发布。

position 下 cmd=0 表示转到 0 rad。当前退出时关闭通信并保持目标位置。旧程序的 PWM 归零、release/grasp 调用和夹爪初始化需要先核对模式。

**状态工具**

```bash
python3 print_joint_states.py  # 每 0.1 秒打印原始 JointState
python3 monitor_px100.py      # 每 0.1 秒打印 EE、姿态、关节与夹爪
```

monitor_px100.py 用官方模型正运动学，XYZ 为基座毫米坐标，姿态为度，欧拉角顺序为 Rz(yaw) Ry(pitch) Rx(roll)。pitch 接近正负 90° 时欧拉角不唯一。开口由左右夹指位置差估算，effort 保留驱动原值。

teach_ee.py 仍是早期 PWM 夹爪卸力工具，要求夹爪为 PWM，当前位置模式下会在卸力前报告模式不匹配。claw_in_out.py、move_ee.py、go_to_pre_grasp.py 含旧初始化或 PWM 操作，使用前先阅读文件开头的说明。

**验证范围与注意事项**

- 用户已确认当前 simple_pick.py 在现场能够抓取。功能修改曾用模拟接口检查角度、顺序、失败处理和连接清理，实物效果仍需现场确认。
- 指令返回值及等待时间代表流程进度。当前缺少编码器到位闭环、接触确认、完整碰撞检测和支撑面检测。
- 观测目标为码中心，EE 为官方运动学模型末端参考点，物块中心与夹爪工具长度需要按实物补偿。
- 固定外参和示教姿态依赖安装关系，更换相机或机械臂位置后需重新核对。每次只改一个参数便于定位问题。
- 固定闭合角度可能在接触后持续出力，堵转、异常发热或电机告警时停止动作并检查。
- 现场曾出现 NUC 供电中断和底座过载。驱动启动可能自动上力，相关供电与硬件问题需处理后再运行。

**成功基线与后续维护**

[baselines/successful_pick_20261208](baselines/successful_pick_20261208) 保存用户在 2026-12-08 确认成功时的原始 simple_pick.py、gripper_angles.py 和 manifest.json，包含参数与 SHA256。本次文档整理保留基线原始字节，主目录作为继续开发的入口。

后续加功能时保留 position 夹爪约定、先转底座后接近的顺序，以及各接口单位。旧标定工具中的外参、路线和夹爪模式与当前程序可能不同。

**全部 Python 程序索引**

每个程序开头均说明用途和注意事项，主要函数补充输入、返回值与连接管理说明。baselines 内为原始快照。

| 文件 | 用途 |
| --- | --- |
| [__init__.py](__init__.py) | PX100 控制源码目录。主要入口为 simple_pick.py 和 simple_release.py，调用方式见本目录 README.md。 |
| [claw_in_out.py](claw_in_out.py) | 早期夹爪试验脚本，当前保留作为接口迁移记录。 |
| [get_ee_catestian.py](get_ee_catestian.py) | 通过 TF 只读查询 px100/base_link 到 px100/ee_gripper_link 的末端位姿。 |
| [get_p_base.py](get_p_base.py) | 早期单目 ArUco PnP 和相机到基座坐标转换示例。 |
| [get_px100_state.py](get_px100_state.py) | 早期只读关节位置打印器，订阅 /px100/joint_states。 |
| [go_to_pre_grasp.py](go_to_pre_grasp.py) | 早期示教姿态往返示例，按斜下、斜上、正前 PRE、原路回 HOME 执行。 |
| [gohome.py](gohome.py) | 将机械臂移动到文件内定义的 HOME_JOINTS，单位 rad。 |
| [gripper_angles.py](gripper_angles.py) | 当前位置模式夹爪接口，供 simple_pick.py 和 simple_release.py 导入。 |
| [monitor_px100.py](monitor_px100.py) | 只读打印关节与夹爪信息，并通过官方 PX100 模型计算 EE XYZ 和姿态。 |
| [move_ee.py](move_ee.py) | 早期固定 XYZ 运动和 PWM 闭爪示例，执行会驱动实物。 |
| [print_joint_states.py](print_joint_states.py) | 只读打印 /px100/joint_states 的 name、position、velocity、effort 和时间戳。 |
| [simple_pick.py](simple_pick.py) | 当前 RGB-D 抓取入口，现场已确认可以抓取带 0 号 ArUco 码的小物块。 |
| [simple_release.py](simple_release.py) | 当前物块放置入口，使用 position 模式张爪，随后返回自定义 HOME。 |
| [teach_ee.py](teach_ee.py) | 早期 PWM 夹爪示教工具，卸力后手动摆动并打印末端状态。 |
| [your_name/aruco_pose.py](your_name/aruco_pose.py) | 单目 PnP 检测 0 号码的旋转向量和平移向量，依赖写死的码边长和相机内参。 |
| [your_name/aruco_probe.py](your_name/aruco_probe.py) | 对一帧彩色图尝试多种 ArUco 字典，输出编号并保存 aruco_probe.png。导入模块就会创建节点和等待图像。 |
| [your_name/base_xyz.py](your_name/base_xyz.py) | 调用 camera_xyz 的观测，将相机坐标通过本文件 R/T_MM 转换为基座毫米坐标。 |
| [your_name/calib_collect.py](your_name/calib_collect.py) | 早期手动末端对点采集，卸力后记录相机 PnP 点与 EE 点到 calib_pairs.json。导入就会建立连接并进入采集流程。 |
| [your_name/calib_manual.py](your_name/calib_manual.py) | 早期交互式末端对点采集，记录 cam/base/T 并保存 calib_pairs.json。导入即创建控制对象和执行交互，包含力矩切换。 |
| [your_name/camera_xyz.py](your_name/camera_xyz.py) | 独立接收彩色、对齐深度和相机参数，持续打印 0 号码中心在光学坐标系中的位置。 |
| [your_name/px100_grasp/arm.py](your_name/px100_grasp/arm.py) | 早期机械臂适配层，封装反馈新鲜度、关节到位、夹爪张闭和连接清理，夹爪采用 PWM。 |
| [your_name/px100_grasp/aruco_depth.py](your_name/px100_grasp/aruco_depth.py) | RGB-D 码中心和表面法线检测，可导入 locate_marker 或用命令行处理保存的图像。 |
| [your_name/px100_grasp/camera_to_base.py](your_name/px100_grasp/camera_to_base.py) | 观察 ArUco 码中心后使用本文件写死的 R/T 转换并打印基座毫米坐标。 |
| [your_name/px100_grasp/coordinates.py](your_name/px100_grasp/coordinates.py) | 早期 PX100 四轴几何、外参转换、侧抓路径、正逆运动学和关节路线检查。 |
| [your_name/px100_grasp/pick_once.py](your_name/px100_grasp/pick_once.py) | 早期一次 RGB-D 侧面夹取并回 HOME，使用 px100_grasp 的反馈检查与 PWM 夹爪适配层。 |
| [your_name/px100_grasp/reach_marker.py](your_name/px100_grasp/reach_marker.py) | 早期张爪并让 EE 接近静止码中心的单次运动入口，使用旧适配层。 |
| [your_name/px100_grasp/run_grasp.py](your_name/px100_grasp/run_grasp.py) | 早期模块化抓取入口，默认只读预览，按命令参数执行检测、路径预览和实际动作。 |
| [your_name/px100_grasp/vision.py](your_name/px100_grasp/vision.py) | 接收同步 RGB-D 观测并等待静止码，封装 Reader 和 camera 上下文管理器。 |
| [your_name/px100_pick/aruco_depth.py](your_name/px100_pick/aruco_depth.py) | 早期项目中的 RGB-D ArUco 检测副本，提供码中心、表面法线和检测诊断。 |
| [your_name/px100_pick/block_target.py](your_name/px100_pick/block_target.py) | 发布码表面中心的相机与机械臂基座坐标，基座转换使用标定文件或 TF，单位 m。 |
| [your_name/px100_pick/calibrate_ee.py](your_name/px100_pick/calibrate_ee.py) | 交互式 EE 对点标定总入口，读取采集参数、记录对应点、拟合并可预览。 |
| [your_name/px100_pick/calibrate_live.py](your_name/px100_pick/calibrate_live.py) | 固定相机点对标定入口，管理观测进程、交互采集、拟合和预览，可能启停相机子进程。 |
| [your_name/px100_pick/check_aruco_depth.py](your_name/px100_pick/check_aruco_depth.py) | locate_marker 的离线回归测试，使用合成图像与深度，执行不连接机械臂。 |
| [your_name/px100_pick/collect_ee.py](your_name/px100_pick/collect_ee.py) | 用关节反馈推算 EE，人工对准码中心采集对应点，检查采集前后是否移动并保存数据。 |
| [your_name/px100_pick/collect_pairs.py](your_name/px100_pick/collect_pairs.py) | 人工输入基座坐标，配合相机观测采集点对，追加保存到标定文件。 |
| [your_name/px100_pick/ee_feedback.py](your_name/px100_pick/ee_feedback.py) | 标定使用的编码器反馈工具，含串口所有权检查、总线读取和 ROS 反馈接口，部分操作涉及力矩。 |
| [your_name/px100_pick/fit_camera.py](your_name/px100_pick/fit_camera.py) | 用同一点的相机/基座对应坐标拟合刚体变换 p_base = R @ p_camera + t，单位 m，保存标定和误差。 |
| [your_name/px100_pick/pick_block.py](your_name/px100_pick/pick_block.py) | 早期侧贴码方块顶抓规划与执行入口，包含标定、反馈、悬停路径检查，使用旧夹爪控制。 |
| [your_name/read_ee.py](your_name/read_ee.py) | 早期读取官方 get_ee_pose() 的 4x4 末端位姿矩阵。导入即创建机械臂对象，旧夹爪初始化可能与 position 模式冲突。 |
| [your_name/taught_pick.py](your_name/taught_pick.py) | 早期按示教路线抓取、搜索 pitch 的控制入口，依赖 px100_grasp 模块，包含 PWM 夹爪逻辑。 |
