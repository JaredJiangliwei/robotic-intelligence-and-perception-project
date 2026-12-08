#!/usr/bin/env python3
"""只读打印关节与夹爪信息，并通过官方 PX100 模型计算 EE XYZ 和姿态。

订阅 /px100/joint_states，每 0.1 秒显示一次；不创建机械臂控制对象。
XYZ 属于 px100/base_link，单位 mm；显示 roll/pitch/yaw 为度，关节角为 rad。
姿态约定为 Rz(yaw) Ry(pitch) Rx(roll)，pitch 接近正负 90 度时欧拉角表示不唯一。
夹爪开口由左右夹指位置差估算，effort 保留驱动原始数值。反馈过期时显示提示。
"""
import math
import os
import time

import modern_robotics as mr
import numpy as np
import rclpy
from sensor_msgs.msg import JointState
from interbotix_xs_modules.xs_robot import mr_descriptions


PRINT_INTERVAL = 0.5
JOINTS = ["waist", "shoulder", "elbow", "wrist_angle"]


def number(value):
    """将可用数值格式化为四位小数，缺失或非有限值显示为未知。"""
    if value is None or not math.isfinite(value):
        return "未知"
    return f"{value:.4f}"


def describe(msg):
    """由一条 JointState 生成 EE、四关节及夹爪状态文字，使用官方 FK 模型，反馈不足时返回提示。"""
    positions = dict(zip(msg.name, msg.position))
    velocities = dict(zip(msg.name, msg.velocity))
    efforts = dict(zip(msg.name, msg.effort))
    if not all(name in positions and math.isfinite(positions[name]) for name in JOINTS):
        return "尚未收到完整的四关节位置"

    q = np.array([positions[name] for name in JOINTS])
    pose = mr.FKinSpace(mr_descriptions.px100.M, mr_descriptions.px100.Slist, q)
    x, y, z = pose[:3, 3] * 1000
    rotation = pose[:3, :3]
    horizontal = math.hypot(rotation[0, 0], rotation[1, 0])
    pitch = math.atan2(-rotation[2, 0], horizontal)
    if horizontal > 1e-6:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])

    left = positions.get("left_finger")
    right = positions.get("right_finger")
    opening = None
    if left is not None and right is not None:
        opening = (left - right) * 1000

    angles = ", ".join(number(positions[name]) for name in JOINTS)
    speeds = ", ".join(number(velocities.get(name)) for name in JOINTS)
    loads = ", ".join(number(efforts.get(name)) for name in JOINTS)
    return (
        f"EE XYZ(mm) [{x:.1f}, {y:.1f}, {z:.1f}]  "
        f"roll={math.degrees(roll):.1f}° pitch={math.degrees(pitch):.1f}° "
        f"yaw={math.degrees(yaw):.1f}°\n"
        f"关节(rad) [{angles}]  速度(rad/s) [{speeds}]  effort原始值 [{loads}]\n"
        f"夹爪开口(mm) {number(opening)}  "
        f"电机角度(rad) {number(positions.get('gripper'))}  "
        f"速度(rad/s) {number(velocities.get('gripper'))}  "
        f"effort原始值 {number(efforts.get('gripper'))}"
    )


def main():
    """建立只读订阅与 0.1 秒打印定时器，Ctrl+C 后清理 ROS 节点。"""
    os.environ.setdefault("ROS_DOMAIN_ID", "23")
    rclpy.init(args=[])
    node = rclpy.create_node("monitor_px100")
    latest = []
    received_at = [0.0]

    def receive(msg):
        """记录最新关节消息与本机接收时间，不发送控制指令。"""
        latest[:] = [msg]
        received_at[0] = time.monotonic()

    def show():
        """打印最近消息；缺少数据或超过 0.5 秒未更新时输出等待提示。"""
        if not latest:
            print("等待 /px100/joint_states，请确认机械臂驱动已开启……", flush=True)
            return
        age = time.monotonic() - received_at[0]
        if age > 0.5:
            print(f"关节反馈已中断 {age:.1f} 秒，等待新数据……", flush=True)
            return
        print(describe(latest[0]), flush=True)

    node.create_subscription(JointState, "/px100/joint_states", receive, 10)
    node.create_timer(PRINT_INTERVAL, show)
    print("只读监听，Ctrl+C 退出。关节顺序为底座、肩、肘、腕。", flush=True)
    print("EE 坐标系为 px100/base_link；夹爪开口由夹指位置估算。", flush=True)
    print("effort 保留驱动原值；姿态采用 Rz(yaw) Ry(pitch) Rx(roll)。", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
