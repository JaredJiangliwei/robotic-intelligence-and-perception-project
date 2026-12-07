#!/usr/bin/env python3
"""接收已启动的 ROS 相机数据，识别 0 号码，转换坐标，按示教路线抓取。

运行前启动 PX100 驱动和 RealSense ROS 相机驱动（开启深度对齐）。
使用原有 ROS 2、cv_bridge、message_filters、OpenCV、NumPy 和 Interbotix 环境。
R、T_MM 使用此前的近似外参，目标是码中心，未补偿物块中心和夹爪工具长度。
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
from interbotix_xs_msgs.msg import JointSingleCommand


# ---------- 平时只调这里 ----------
MARKER_ID = 0
T_MM = np.array([-46.5, 35.0, 327.3])  # 相机原点在基座下的位置，mm
OFFSET_MM = np.array([0.0, 0.0, 0.0])  # 抓取位置额外修正，基座 XYZ，mm
SPEED_DEG_S = 16.0                     # 关节速度，数值越大越快
GRIP_PRESSURE = 0.25                   # 官方夹爪力度参数，0 到 1

HOME = [-0.0445, -0.2991, 0.7409, 1.0661]
TILT_DOWN = [1.1014, -0.1549, 0.9050, 0.5246]
TILT_PRE = [1.1106, -0.2700, -1.3790, 0.1166]
PRE = [0.0, -0.1979, -1.3775, 0.1212]

R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])


def read_camera():
    """接收相机驱动的数据，返回码中心的相机 XYZ，单位 mm。"""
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
    """把一个大动作拆成小步，避免关节突然甩过去。"""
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
    os.environ.setdefault("ROS_DOMAIN_ID", "23")
    if not math.isfinite(SPEED_DEG_S) or SPEED_DEG_S <= 0:
        raise ValueError("SPEED_DEG_S 必须大于 0")

    camera_xyz = read_camera()
    base_xyz = R @ camera_xyz + T_MM
    target_xyz = base_xyz + OFFSET_MM
    print("相机 XYZ (mm)", camera_xyz.round(2), flush=True)
    print("基座下码中心 XYZ (mm)", base_xyz.round(2), flush=True)
    print("最终抓取 XYZ (mm)", target_xyz.round(2), flush=True)
    if target_xyz[0] <= 0 or not np.all(np.isfinite(target_xyz)):
        raise ValueError("目标坐标无效或位于机械臂后方")

    bot = InterbotixManipulatorXS("px100", "arm", "gripper", gripper_pressure=GRIP_PRESSURE)
    try:
        # 这里只计算关节角，找到抓姿前不会移动。
        bot.arm.set_trajectory_time(moving_time=30.0, accel_time=1.0)
        grasp_joints = None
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

        print("张开夹爪，等待")
        bot.gripper.release()
        bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=0.0))
        move(bot, grasp_joints, "抓取位置")
        print("闭合夹爪", flush=True)
        bot.gripper.grasp()

        # 先保持朝向收回手臂，再转回中间。
        move(bot, aimed_pre, "保持朝向退回 PRE")
        move(bot, PRE, "底座转回中间")
        move(bot, TILT_PRE, "返回 TILT_PRE")
        move(bot, TILT_DOWN, "返回 TILT_DOWN")
        move(bot, HOME, "返回 HOME")
        print("动作指令已执行完，2 秒后停止夹爪输出，请托住物块", flush=True)
        time.sleep(2)
    finally:
        # 报错或按 Ctrl+C 时也停止夹爪持续输出。
        try:
            bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=0.0))
        finally:
            bot.shutdown()


if __name__ == "__main__":
    main()
