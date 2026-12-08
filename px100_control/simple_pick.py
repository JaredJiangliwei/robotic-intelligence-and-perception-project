#!/usr/bin/env python3
"""当前 RGB-D 抓取入口，现场已确认可以抓取带 0 号 ArUco 码的小物块。

前提是相机与 PX100 驱动已开启，彩色图、对齐深度和 CameraInfo 在同一 ROS 域。
依赖同目录 gripper_angles.py；机械臂对象以 gripper_name=None 创建，夹爪使用 position 模式。
main() 依次读取坐标、转换到基座、搜索抓姿、走示教点、单独转底座、张爪、接近、闭爪、返回 HOME。
相机和计算过程使用毫米；调用官方 XYZ 接口时换成米，关节角和 SDK 姿态参数使用弧度。
R/T_MM 为当前安装的近似外参。目标是码中心，EE 是官方运动学模型的末端参考点。
程序没有物块接触检测或完整碰撞检查，分步运动等待结束也不代表编码器已确认到位。
main() 创建并关闭自己的机械臂连接，read_camera() 管理默认 ROS context 的初始化和关闭。
成功基线见 baselines/successful_pick_20261208，后续修改优先核对坐标系、角度、路线和夹爪模式。
"""
import math
import os
import time

import cv2
import numpy as np
import rclpy
import message_filters
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from rclpy.qos import qos_profile_sensor_data
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from gripper_angles import set_position_mode, open_gripper, close_gripper, OPEN_ANGLE, CLOSE_ANGLE


# ---------- 平时只调这里 ----------
MARKER_ID = 0
T_MM = np.array([-46.5, 35.0, 327.3])  # 相机原点在基座下的位置，mm
OFFSET_MM = np.array([0.0, 0.0, 0.0])  # 抓取位置额外修正，基座 XYZ，mm
SPEED_DEG_S = 16.0                     # 关节速度，数值越大越快

HOME = [-0.0445, -0.2991, 0.7409, 1.0661]
TILT_DOWN = [1.1014, -0.1549, 0.9050, 0.5246]
TILT_PRE = [1.1106, -0.2700, -1.3790, 0.1166]
PRE = [0.0, -0.1979, -1.3775, 0.1212]

R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])


def read_camera():
    """读取已启动相机驱动，返回 ndarray([X, Y, Z])，单位 mm。
    
    要求三个话题同步且采用 camera_color_optical_frame，整数深度按 RealSense ROS 的 mm 解释。
    中心 5x5 深度块至少五个有效值，取中位数去噪；由 CameraInfo 内参反投影。
    两秒内收集五次测量，各坐标轴极差需小于 10 mm；15 秒超时抛 RuntimeError。
    函数会初始化并关闭默认 ROS context，请从当前独立入口调用，不要在已 spin 的节点内直接重入。
    """
    rclpy.init(args=[])
    node = rclpy.create_node("simple_pick_camera")
    try:
        bridge = CvBridge()
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        parameters.adaptiveThreshWinSizeMax = 53
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        points = []
        window_start = [0.0]

        def receive(color, depth, info):
            # 彩色图找码，已对齐的深度图给出距离，相机参数用于计算 XYZ。
            if (color.header.frame_id != info.header.frame_id
                    or depth.header.frame_id != info.header.frame_id
                    or info.header.frame_id != "camera_color_optical_frame"):
                raise RuntimeError("相机坐标系不一致，请开启深度对齐")
            image = bridge.imgmsg_to_cv2(color, "bgr8")
            corners, ids, rejected = detector.detectMarkers(image)
            if ids is None or np.count_nonzero(ids == MARKER_ID) != 1:
                return
            index = ids.flatten().tolist().index(MARKER_ID)
            u, v = corners[index].reshape(4, 2).mean(axis=0)
            x, y = int(round(u)), int(round(v))
            depth_image = bridge.imgmsg_to_cv2(depth, "passthrough")
            if depth_image.shape != image.shape[:2]:
                raise RuntimeError("深度图与彩色图尺寸不同，请开启深度对齐")
            height, width = depth_image.shape
            patch = depth_image[max(0, y-2):min(height, y+3),
                                max(0, x-2):min(width, x+3)]
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if valid.size < 5:
                return
            if depth.encoding == "16UC1":
                z_mm = float(np.median(valid))  # RealSense ROS 的整数深度单位为 mm
            elif depth.encoding == "32FC1":
                z_mm = float(np.median(valid)) * 1000
            else:
                raise RuntimeError("不支持的深度格式 " + depth.encoding)
            k = np.array(info.k).reshape(3, 3)
            if k[0, 0] <= 0 or k[1, 1] <= 0:
                raise RuntimeError("相机内参无效")
            if info.distortion_model not in ("", "plumb_bob", "rational_polynomial"):
                raise RuntimeError("不支持的相机畸变模型 " + info.distortion_model)
            pixel = np.array([[[u, v]]], dtype=np.float64)
            distortion = np.array(info.d) if len(info.d) else None
            ray = cv2.undistortPoints(pixel, k, distortion).reshape(2)
            # 收集两秒内的有效结果，允许中间偶尔漏检。
            now = time.monotonic()
            if points and now - window_start[0] > 2.0:
                points.clear()
            if not points:
                window_start[0] = now
            points.append(np.array([ray[0] * z_mm, ray[1] * z_mm, z_mm]))

        color_sub = message_filters.Subscriber(
            node, Image, "/camera/camera/color/image_raw", qos_profile=qos_profile_sensor_data)
        depth_sub = message_filters.Subscriber(
            node, Image, "/camera/camera/aligned_depth_to_color/image_raw",
            qos_profile=qos_profile_sensor_data)
        info_sub = message_filters.Subscriber(
            node, CameraInfo, "/camera/camera/color/camera_info",
            qos_profile=qos_profile_sensor_data)
        sync = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub, info_sub], queue_size=8, slop=0.05)
        sync.registerCallback(receive)
        print("接收已有相机数据，寻找 0 号码……", flush=True)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if len(points) >= 5:
                samples = np.array(points[-5:])
                if np.max(np.ptp(samples, axis=0)) < 10:
                    return np.median(samples, axis=0)
                points.clear()
        raise RuntimeError("15 秒内没有稳定坐标，请检查相机话题、深度对齐和码是否可见")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def move(bot, joints, name):
    """将四关节目标（rad）拆成平滑小步，bot 是已有机械臂对象，name 用于日志。
    
    从编码器当前角度起步，按三次平滑曲线每约 0.05 秒发送一次指令。
    速度受 SPEED_DEG_S 和驱动速度上限限制；拒绝指令时抛 RuntimeError。
    函数等待分步指令发送完成，缺少编码器到位闭环和障碍物碰撞检查。
    """
    bot.arm.capture_joint_positions()
    start = np.array(bot.arm.get_joint_commands())
    target = np.array(joints)
    delta = target - start
    speed = min(SPEED_DEG_S, math.degrees(min(bot.arm.group_info.joint_velocity_limits)) * 0.8)
    seconds = max(0.1, 1.5 * max(abs(np.degrees(delta))) / speed)
    steps = math.ceil(seconds / 0.05)
    print(name, "预计", round(steps * 0.05, 1), "秒", flush=True)
    bot.arm.set_trajectory_time(moving_time=0.1, accel_time=0.025)
    for i in range(1, steps + 1):
        u = i / steps
        point = start + delta * (3 * u**2 - 2 * u**3)
        ok = bot.arm.set_joint_positions(point.tolist(), blocking=False)
        if not ok:
            raise RuntimeError("机械臂拒绝了 " + name + " 的关节角指令")
        time.sleep(0.05)
    time.sleep(0.1)


def main():
    """执行完整抓取，读取一次稳定目标，在本函数内创建和关闭控制连接。
    
    基座目标为 R @ camera_xyz + T_MM + OFFSET_MM，单位 mm，传给 SDK 前除以 1000。
    优先朝下搜索 SDK pitch，从 +90 到 -90 度，每步 5 度；yaw 由 X/Y 自动确定。
    先经过示教姿态再单独转底座；放开、接近、闭爪后先同向退回再转回 HOME。
    正常结束返回 None，夹爪保持 CLOSE_ANGLE；出错会清理通信，异常继续向外抛出。
    """
    os.environ.setdefault("ROS_DOMAIN_ID", "23")
    if not math.isfinite(SPEED_DEG_S) or SPEED_DEG_S <= 0:
        raise ValueError("SPEED_DEG_S 必须大于 0")

    camera_xyz = read_camera()
    # 相机毫米坐标 -> 基座毫米坐标；OFFSET_MM 也沿基座 XYZ 修正。
    base_xyz = R @ camera_xyz + T_MM
    target_xyz = base_xyz + OFFSET_MM
    print("相机 XYZ (mm)", camera_xyz.round(2), flush=True)
    print("基座下码中心 XYZ (mm)", base_xyz.round(2), flush=True)
    print("最终抓取 XYZ (mm)", target_xyz.round(2), flush=True)
    if target_xyz[0] <= 0 or not np.all(np.isfinite(target_xyz)):
        raise ValueError("目标坐标无效或位于机械臂后方")

    # None 跳过只支持 PWM/current 的官方夹爪对象，夹爪由位置命令单独控制。
    bot = InterbotixManipulatorXS("px100", "arm", None)
    try:
        set_position_mode(bot)
        # 这里只计算关节角，找到抓姿前不会移动。
        bot.arm.set_trajectory_time(moving_time=30.0, accel_time=1.0)
        grasp_joints = None
        # 不指定 yaw，四轴 SDK 会按 atan2(y, x) 选择自然的底座朝向。
        for elevation in range(-90, 91, 5):
            pitch = math.radians(-elevation)  # 朝下仰角为负，对应 SDK pitch 为正
            joints, success = bot.arm.set_ee_pose_components(
                x=float(target_xyz[0] / 1000), y=float(target_xyz[1] / 1000),
                z=float(target_xyz[2] / 1000), roll=0.0, pitch=pitch, execute=False)
            if success:
                grasp_joints = joints
                print("选中抓取仰角", elevation, "度；SDK pitch", pitch, "rad", flush=True)
                print("抓取关节角 (rad)", joints, flush=True)
                break
        if grasp_joints is None:
            raise RuntimeError("这个位置没有找到可用抓姿")

        move(bot, TILT_DOWN, "TILT_DOWN")
        move(bot, TILT_PRE, "TILT_PRE")
        move(bot, PRE, "PRE")

        # 保持 PRE 的肩、肘、腕姿态，只转底座，对准目标后再接近。
        aimed_pre = PRE.copy()
        aimed_pre[0] = float(grasp_joints[0])
        print("先转底座到", round(math.degrees(aimed_pre[0]), 1), "度", flush=True)
        move(bot, aimed_pre, "转底座对准目标")
        time.sleep(0.3)

        print(f"夹爪完全张开到 {OPEN_ANGLE} rad", flush=True)
        open_gripper(bot)
        move(bot, grasp_joints, "抓取位置")
        print(f"夹爪闭合到 {CLOSE_ANGLE} rad", flush=True)
        close_gripper(bot)

        # 先保持朝向收回手臂，再转回中间。
        move(bot, aimed_pre, "保持朝向退回 PRE")
        move(bot, PRE, "底座转回中间")
        move(bot, TILT_PRE, "返回 TILT_PRE")
        move(bot, TILT_DOWN, "返回 TILT_DOWN")
        move(bot, HOME, "返回 HOME")
        print(f"动作完成，夹爪在位置模式下保持 {CLOSE_ANGLE} rad。", flush=True)
    finally:
        # 位置模式保持最后目标，退出时清理通信。
        bot.shutdown()


if __name__ == "__main__":
    main()
