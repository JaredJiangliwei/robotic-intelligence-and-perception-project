# PX100 抓取程序

当前主要入口是 [simple_pick.py](simple_pick.py)。这一版已在现场出现成功抓取，后续主要调整这个文件。

## 运行

先开启 PX100 机械臂驱动和 RealSense 相机驱动，相机需要开启深度对齐。使用机器人原有 ROS 2 和 Interbotix Python 环境，需要 NumPy、OpenCV、cv_bridge、message_filters。

相机、机械臂和运行脚本的终端使用相同的 ROS 域，当前默认值为 23。

```bash
export ROS_DOMAIN_ID=23
python3 ~/jlwbb_ws/src/px100_control/px100_control/simple_pick.py
```

程序读取 0 号 ArUco 码，转换到基座坐标，搜索可达抓姿。到达 PRE 姿态后先单独转底座对准物块，再伸向抓取位置并闭爪。返回时先保持朝向收回到 PRE，再转回中间，沿示教路线回 HOME。

相机识别允许在两秒内收集五次稳定的有效坐标。彩色图、对齐深度和相机参数的话题写在文件中。

## 常调参数

| 参数 | 用途 |
| --- | --- |
| `MARKER_ID` | 目标码编号，当前为 0 |
| `T_MM` | 相机原点在基座坐标中的估算位置，单位毫米 |
| `OFFSET_MM` | 抓取位置的额外 XYZ 修正，单位毫米 |
| `SPEED_DEG_S` | 关节分步移动的速度上限，单位度/秒 |
| `GRIP_PRESSURE` | 夹爪力度参数，范围 0 到 1 |
| `HOME / TILT_DOWN / TILT_PRE / PRE` | 四组示教关节角，单位弧度 |

当前现场版本使用 `T_MM = [-46.5, 35.0, 327.3]`。此值需要随相机安装位置调整。抓取目标是码中心，尚未自动补偿物块中心和夹爪工具长度。

文件中 `bot.gripper.release()` 张开夹爪，`bot.gripper.grasp()` 闭合夹爪。这两个调用目前使用安装的官方接口的默认等待时间，现场安装版本为 1 秒。要改张开等待时间，在调用处写 `bot.gripper.release(delay=5.0)`。

## 两个辅助程序

| 文件 | 用途 |
| --- | --- |
| [monitor_px100.py](monitor_px100.py) | 每 0.1 秒打印 EE 坐标、姿态、关节和夹爪状态，只读取信息 |
| [teach_ee.py](teach_ee.py) | 四个关节和夹爪卸力，手动摆动时打印 EE 状态，按 Ctrl+C 后同步角度并恢复力矩 |

使用 `teach_ee.py` 时先托住手臂。退出时停止摆动再按 Ctrl+C。供电中断、驱动退出或电机故障时，自动恢复力矩可能失败。

## 现场状态

已调整 ArUco 检测参数，并加入先转底座后接近的动作顺序。供电中断和底座过载曾在现场发生，运行前需要确认相关问题已处理。当前动作按示教关节路线执行，缺少完整的障碍物碰撞检查。

其他脚本、`your_name/` 中的标定数据和图片保留作为早期调试资料。阅读和调试从 `simple_pick.py` 开始即可。
