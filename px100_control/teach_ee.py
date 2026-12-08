#!/usr/bin/env python3
"""早期 PWM 夹爪示教工具，卸力后手动摆动并打印末端状态。

进入时要求四个关节为 position、夹爪为 PWM，随后给四个关节和夹爪卸力。
Ctrl+C 退出时同步四关节目标后恢复力矩，并把夹爪 Goal_PWM 归零后恢复其力矩。
当前 position 夹爪流程与这里的 PWM 前置检查不兼容，直接运行会在卸力前报告模式不匹配。
运行涉及力矩切换，手臂需要支撑；驱动退出、断电或强制杀进程时不能保证恢复。
该版本保留供理解早期示教流程，当前只读状态使用 monitor_px100.py。
"""
import math
import os
import time

import modern_robotics as mr
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from interbotix_xs_msgs.srv import RegisterValues, TorqueEnable
from interbotix_xs_modules.xs_robot import mr_descriptions


JOINTS = ["waist", "shoulder", "elbow", "wrist_angle"]
PRINT_INTERVAL = 0.2  # 每隔多少秒打印一次


def call(node, client, request):
    """等待指定 ROS 服务并调用，请求超时或服务异常会抛出。"""
    if not client.wait_for_service(timeout_sec=2):
        raise RuntimeError("机械臂驱动服务不可用")
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=3)
    if not future.done():
        raise RuntimeError("机械臂驱动服务响应超时")
    return future.result()


def read_register(node, reader, register):
    """读取 arm 组四个电机的同名寄存器，返回四个原始整数值。"""
    result = call(node, reader, RegisterValues.Request(
        cmd_type="group", name="arm", reg=register))
    if len(result.values) != 4:
        raise RuntimeError("未读到完整的电机寄存器 " + register)
    return list(result.values)


def read_gripper(node, reader, register):
    """读取 gripper 的单个寄存器，返回原始整数值。"""
    result = call(node, reader, RegisterValues.Request(
        cmd_type="single", name="gripper", reg=register))
    if len(result.values) != 1:
        raise RuntimeError("未读到夹爪寄存器 " + register)
    return result.values[0]


def restore_gripper(node, reader, writer, torque):
    """早期 PWM 恢复流程，确认 PWM 模式、清零 Goal_PWM、恢复夹爪力矩并核对。"""
    if read_gripper(node, reader, "Operating_Mode") != 16:
        raise RuntimeError("夹爪已离开 PWM 模式，无法自动恢复力矩")
    call(node, writer, RegisterValues.Request(
        cmd_type="single", name="gripper", reg="Goal_PWM", value=0))
    if read_gripper(node, reader, "Goal_PWM") != 0:
        raise RuntimeError("夹爪输出未归零，无法自动恢复力矩")
    call(node, torque, TorqueEnable.Request(cmd_type="single", name="gripper", enable=True))
    if read_gripper(node, reader, "Torque_Enable") != 1:
        raise RuntimeError("夹爪未能恢复力矩，请检查电机故障")
    print("夹爪已恢复力矩，PWM 输出为 0。", flush=True)


def restore_torque(node, reader, writer, torque):
    """将四关节 Goal_Position 同步到当前编码器位置，核对未继续摆动后恢复力矩。"""
    print("\n请停止摆动并托住手臂，正在同步当前角度……", flush=True)
    positions = read_register(node, reader, "Present_Position")
    lower = read_register(node, reader, "Min_Position_Limit")
    upper = read_register(node, reader, "Max_Position_Limit")
    for i in range(4):
        if not lower[i] <= positions[i] <= upper[i]:
            raise RuntimeError(JOINTS[i] + " 当前角度超出电机位置限位，请托住手臂")
        call(node, writer, RegisterValues.Request(
            cmd_type="single", name=JOINTS[i], reg="Goal_Position", value=positions[i]))
    goals = read_register(node, reader, "Goal_Position")
    actual = read_register(node, reader, "Present_Position")
    if goals != positions or max(abs(a-b) for a, b in zip(actual, positions)) > 5:
        raise RuntimeError("同步时手臂仍在移动或目标未写入，请托住手臂")
    call(node, torque, TorqueEnable.Request(cmd_type="group", name="arm", enable=True))
    if read_register(node, reader, "Torque_Enable") != [1, 1, 1, 1]:
        raise RuntimeError("部分关节未能恢复力矩，请托住手臂并检查电机故障")
    print("四个关节已恢复力矩，保持退出时的姿态。", flush=True)


def main():
    """要求 arm position、gripper PWM；卸力后显示 FK，Ctrl+C 后尝试恢复，需托住手臂。"""
    os.environ.setdefault("ROS_DOMAIN_ID", "23")
    # 保留 Ctrl+C 给 Python 处理，确保退出时 ROS 服务仍可使用。
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("teach_ee")
    reader = node.create_client(RegisterValues, "/px100/get_motor_registers")
    writer = node.create_client(RegisterValues, "/px100/set_motor_registers")
    torque = node.create_client(TorqueEnable, "/px100/torque_enable")
    angles = []
    last_message = [0.0]
    restore_needed = False
    restore_gripper_needed = False

    def receive(msg):
        """提取四关节有限位置值并记录接收时间，供正运动学计算使用。"""
        values = dict(zip(msg.name, msg.position))
        if all(name in values for name in JOINTS):
            q = [values[name] for name in JOINTS]
            if all(math.isfinite(value) for value in q):
                angles[:] = q
                last_message[0] = time.monotonic()

    node.create_subscription(JointState, "/px100/joint_states", receive, 10)
    try:
        deadline = time.monotonic() + 5
        while not angles and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not angles:
            raise RuntimeError("没有关节反馈，请先启动 PX100 驱动")
        if read_register(node, reader, "Hardware_Error_Status") != [0, 0, 0, 0]:
            raise RuntimeError("电机有硬件告警，请先处理故障")
        if read_register(node, reader, "Operating_Mode") != [3, 3, 3, 3]:
            raise RuntimeError("四个关节需要使用标准 position 模式")
        if read_gripper(node, reader, "Operating_Mode") != 16:
            raise RuntimeError("夹爪需要使用标准 PWM 模式")

        print("即将关闭四个关节和夹爪的力矩，请托住手臂。2 秒后卸力。", flush=True)
        time.sleep(2)
        restore_needed = True
        call(node, torque, TorqueEnable.Request(cmd_type="group", name="arm", enable=False))
        if read_register(node, reader, "Torque_Enable") != [0, 0, 0, 0]:
            raise RuntimeError("部分关节卸力失败")
        restore_gripper_needed = True
        call(node, torque, TorqueEnable.Request(cmd_type="single", name="gripper", enable=False))
        call(node, writer, RegisterValues.Request(
            cmd_type="single", name="gripper", reg="Goal_PWM", value=0))
        if read_gripper(node, reader, "Torque_Enable") != 0:
            raise RuntimeError("夹爪卸力失败")
        print("四个关节和夹爪均已卸力，可以手动摆动。按 Ctrl+C 恢复力矩。", flush=True)
        print("XYZ 为 px100/base_link 下的 EE 坐标，单位 mm；姿态角单位为度。", flush=True)
        next_print = 0.0
        while True:
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if now - last_message[0] > 2:
                raise RuntimeError("关节反馈中断")
            if now < next_print:
                continue
            next_print = now + PRINT_INTERVAL
            pose = mr.FKinSpace(mr_descriptions.px100.M,
                               mr_descriptions.px100.Slist, np.array(angles))
            x, y, z = pose[:3, 3] * 1000
            rotation = pose[:3, :3]
            # R = Rz(yaw) Ry(pitch) Rx(roll)，欧拉角在 pitch=±90° 附近不唯一。
            horizontal = math.hypot(rotation[0, 0], rotation[1, 0])
            pitch = math.atan2(-rotation[2, 0], horizontal)
            if horizontal > 1e-6:
                roll = math.atan2(rotation[2, 1], rotation[2, 2])
                yaw = math.atan2(rotation[1, 0], rotation[0, 0])
            else:
                roll = 0.0
                yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
            print(f"XYZ(mm) [{x:7.1f}, {y:7.1f}, {z:7.1f}]  "
                  f"roll={math.degrees(roll):7.1f}°  "
                  f"pitch={math.degrees(pitch):7.1f}°  yaw={math.degrees(yaw):7.1f}°  "
                  f"关节(rad) {np.round(angles, 4)}", flush=True)
    except KeyboardInterrupt:
        print("\n结束读取。", flush=True)
    finally:
        try:
            try:
                if restore_needed:
                    restore_torque(node, reader, writer, torque)
            finally:
                if restore_gripper_needed:
                    restore_gripper(node, reader, writer, torque)
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("程序停止：", error, flush=True)
        raise SystemExit(1)
