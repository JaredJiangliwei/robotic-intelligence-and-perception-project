#!/usr/bin/env python3
"""用关节反馈推算 EE，人工对准码中心采集对应点，检查采集前后是否移动并保存数据。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
用已测关节反馈和固定相机采集 PX100 末端对点标定数据。
"""

import argparse
import json
from collections import deque
import math
import os
from pathlib import Path
import select
import sys
import time

import numpy as np

from collect_pairs import CaptureWindow, read_records
from fit_camera import array, save_result


JOINTS = ("waist", "shoulder", "elbow", "wrist_angle")
BASE_FRAME = "px100/base_link"
EE_FRAME = "px100/ee_gripper_link"
METHOD = "px100_measured_ee"


def load_fk():
    import modern_robotics as mr
    try:
        from interbotix_xs_modules.xs_robot.mr_descriptions import px100
    except ImportError:
        from interbotix_xs_modules.mr_descriptions import px100
    home = array(px100.M, (4, 4), "PX100 M")
    screws = array(px100.Slist, (6, 4), "PX100 Slist")
    return lambda q: mr.FKinSpace(home, screws, q)


def checked_pose(value):
    pose = array(value, (4, 4), "base<-ee")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)):
        raise ValueError("PX100 末端姿态矩阵无效")
    return pose


def contact_point(pose, offset):
    return pose[:3, 3] + pose[:3, :3] @ offset


def read_session(args):
    rows = read_records(args.output, args.camera_frame, args.base_frame, args.topic)
    for n, row in enumerate(rows, 1):
        if (row.get("method") != METHOD or row.get("ee_frame") != args.ee_frame
                or row.get("joint_topic") != args.joint_topic
                or row.get("tcp_offset_applied") is not True):
            raise ValueError("第 {} 条的采点方式、末端坐标系或关节话题不同，请另存文件".format(n))
        stored = array(row.get("tcp_offset_m"), (3,), "tcp_offset_m")
        if not np.allclose(stored, args.offset, atol=1e-10, rtol=0):
            raise ValueError("第 {} 条记录使用不同的 TCP 偏移，请另存文件".format(n))
        pose = checked_pose(row.get("T"))
        if not np.allclose(contact_point(pose, stored), row["base"], atol=1e-7, rtol=0):
            raise ValueError("第 {} 条记录的接触点和末端姿态不一致".format(n))
    return rows


def append_pair(args, record):
    import fcntl
    directory = os.open(str(args.output.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        rows = read_session(args)
        if args.count is not None and len(rows) >= args.count:
            return None
        rows.append(record)
        save_result(args.output, rows)
        return len(rows)
    finally:
        os.close(directory)


class MeasuredJoints:
    def __init__(self, args, start_ns, fk):
        self.args = args
        self.fk = fk
        self.last_stamp = start_ns
        self.samples = deque(maxlen=args.samples)
        self.status = "尚未收到回车后的关节反馈"

    def add(self, msg, stamp, now):
        if stamp <= self.last_stamp or not 0 <= (now - stamp) / 1e9 <= self.args.max_age:
            self.status = "关节时间戳过期、超前或重复"
            return None
        if self.samples and (stamp - self.last_stamp) / 1e9 > self.args.max_gap:
            self.samples.clear()
        self.last_stamp = stamp
        if (len(msg.name) != len(msg.position)
                or any(msg.name.count(name) != 1 for name in JOINTS)):
            self.samples.clear()
            self.status = "关节反馈缺少完整且唯一的 PX100 四轴实测角度"
            return None
        q = np.array([msg.position[msg.name.index(name)] for name in JOINTS], dtype=float)
        if not np.isfinite(q).all():
            self.samples.clear()
            self.status = "关节反馈含无效位置"
            return None
        self.samples.append((stamp, q))
        self.status = "已收到 {} / {} 帧实测关节位置".format(len(self.samples), self.args.samples)
        if len(self.samples) < self.args.samples:
            return None
        measured = np.stack([q for _, q in self.samples])
        median = np.median(measured, axis=0)
        max_deg = float(np.rad2deg(np.max(np.abs(measured - median))))
        if max_deg > self.args.joint_stability_deg:
            self.status = "机械臂仍在移动，关节偏差 {:.2f} 度".format(max_deg)
            return None
        pose = checked_pose(self.fk(median))
        point = contact_point(pose, self.args.offset)
        samples = [contact_point(checked_pose(self.fk(q)), self.args.offset) for q in measured]
        max_mm = float(1000 * np.linalg.norm(np.asarray(samples) - point, axis=1).max())
        if max_mm > self.args.stability_mm:
            self.status = "末端仍在移动，接触点偏差 {:.2f} 毫米".format(max_mm)
            return None
        return {"base": point.tolist(), "T": pose.tolist(), "q_rad": median.tolist(),
                "joint_names": list(JOINTS), "joint_samples": len(measured),
                "joint_max_deviation_deg": max_deg, "tcp_max_deviation_mm": max_mm,
                "joint_first_stamp_ns": self.samples[0][0], "joint_last_stamp_ns": stamp}


class RetryPoint(Exception):
    pass


def confirm(text):
    print(text, flush=True)
    while True:
        action = input("> ").strip().lower()
        if not action:
            return
        if action == "q":
            raise EOFError
        if action == "r":
            raise RetryPoint("已放弃这一点，准备从第一步重采")
        print("按回车继续，输入 r 重采这一点，输入 q 退出。", flush=True)


def capture(node, args):
    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.qos import qos_profile_sensor_data

    start = node.get_clock().now().nanoseconds
    window = CaptureWindow(args, start)
    result = None

    def on_message(msg):
        nonlocal result
        stamp = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        now = node.get_clock().now().nanoseconds
        result = window.add(msg.header.frame_id, stamp, [msg.point.x, msg.point.y, msg.point.z], now)

    subscription = node.create_subscription(PointStamped, args.topic, on_message, qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + args.timeout
        while result is None and rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_subscription(subscription)
    if result is None:
        raise RetryPoint("采集未完成：{}。请重新采这一点".format(window.status))
    return result


def pose_before_key(frames, cutoff, args, fk):
    # Use the last poll before the terminal reported the return key.
    eligible = [frame for frame in frames if frame[0] <= cutoff and frame[1] <= cutoff]
    if not eligible or (cutoff - eligible[-1][0]) / 1e9 > min(args.max_age, 0.2):
        raise RetryPoint("回车前缺少新鲜的关节反馈")
    window = MeasuredJoints(args, 0, fk)
    result = None
    for stamp, received, msg in eligible[-args.samples:]:
        result = window.add(msg, stamp, received)
    if result is None:
        raise RetryPoint("回车前的末端尚未稳定：" + window.status)
    result["joint_capture_mode"] = "stable_before_confirm"
    result["joint_preconfirm_cutoff_ns"] = cutoff
    return result


def confirm_joints(node, args, fk):
    import rclpy
    from sensor_msgs.msg import JointState
    from rclpy.qos import qos_profile_sensor_data
    frames = deque(maxlen=max(64, 4 * args.samples))
    clock = node.get_clock()
    def receive(msg):
        stamp = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        if not frames or stamp > frames[-1][0]:
            frames.append((stamp, clock.now().nanoseconds, msg))
    sub = node.create_subscription(JointState, args.joint_topic, receive, qos_profile_sensor_data)
    try:
        print("2/3 将选定的末端点对准黑框中心并停稳一秒。保持对准时按回车。"
              "看到第 3 步提示再撤开；r 重采，q 结束。", flush=True)
        cutoff = clock.now().nanoseconds
        while rclpy.ok():
            poll_start = clock.now().nanoseconds
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line or line.strip().lower() == "q":
                    raise EOFError
                if line.strip().lower() == "r":
                    raise RetryPoint("重采当前点")
                if not line.strip():
                    try:
                        return pose_before_key(frames, cutoff, args, fk)
                    except RetryPoint as exc:
                        print(str(exc) + "。请保持对准一秒后再按回车。", flush=True)
            cutoff = poll_start
            rclpy.spin_once(node, timeout_sec=0.02)
        raise EOFError
    finally:
        node.destroy_subscription(sub)


def combine(args, before, joints, after):
    first, last = np.asarray(before["cam"]), np.asarray(after["cam"])
    delta_mm = float(np.linalg.norm(first - last) * 1000)
    if delta_mm > args.recheck_mm:
        raise RetryPoint("撤开夹爪后，码中心变化 {:.2f} 毫米，超过 {:.2f} 毫米；请重新放稳物块"
                         .format(delta_mm, args.recheck_mm))
    return dict(before, **joints, method=METHOD, ee_frame=args.ee_frame, joint_topic=args.joint_topic,
                tcp_offset_applied=True, tcp_offset_m=args.offset.tolist(),
                cam_before=before["cam"], cam_after=after["cam"], recheck_delta_mm=delta_mm,
                recheck_first_stamp_ns=after["first_stamp_ns"], recheck_last_stamp_ns=after["last_stamp_ns"],
                recheck_max_deviation_mm=after["max_deviation_mm"])


def distance_check(record, previous):
    compatible = [row for row in previous if row.get("method") == METHOD
                  and row.get("camera_frame") == record["camera_frame"]
                  and row.get("ee_frame") == record["ee_frame"]
                  and row.get("base_frame") == record["base_frame"]
                  and np.allclose(row["tcp_offset_m"], record["tcp_offset_m"])]
    if len(compatible) < 2:
        return
    cam = np.asarray(record["cam"])
    ee = np.asarray(record["base"])
    delta = [abs(np.linalg.norm(cam-row["cam"]) - np.linalg.norm(ee-row["base"]))
             for row in compatible]
    # A rigid camera-to-base transform preserves inter-point distances.
    # Flag only gross inconsistencies. The independent fit checks remain stricter.
    median_mm = 1000 * np.median(delta)
    if median_mm > 25:
        raise RetryPoint("相机与末端相对已采点的距离不一致（中位差 {:.1f} mm）。"
                         "请确认物块和相机固定，末端仍对准码中心时按回车".format(median_mm))


def run(args):
    args.output = args.output.expanduser().resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = len(read_session(args))
    reference = []
    if args.reference_pairs:
        with args.reference_pairs.open(encoding="utf-8") as stream:
            reference = json.load(stream)
    print("末端对点  |  文件 {}  |  已有 {} 个点".format(args.output, count), flush=True)
    if args.count is not None and count >= args.count:
        print("已达到目标点数 {}。".format(args.count))
        return
    fk = load_fk()
    import rclpy
    rclpy.init(args=[])
    node = rclpy.create_node("collect_px100_measured_ee_pairs")
    print("相机和末端各取 {} 帧，末端使用回车前的实测位置。r 重采，q 保存已有点并退出。".format(args.samples), flush=True)
    print("本次接触点是 {} 原点加 {} 毫米（末端坐标轴）。"
          .format(args.ee_frame, (args.offset * 1000).tolist()), flush=True)
    try:
        while rclpy.ok() and (args.count is None or count < args.count):
            try:
                print("\n第 {} 个点".format(count + 1), flush=True)
                confirm("1/3 放稳物块，夹爪离开，让相机看到完整标签，然后按回车。")
                before = capture(node, args)
                joints = confirm_joints(node, args, fk)
                confirm("3/3 撤开夹爪，保持物块不动，让标签完整可见，然后按回车复核。")
                after = capture(node, args)
                record = combine(args, before, joints, after)
                distance_check(record, reference + read_session(args))
                saved = append_pair(args, record)
                if saved is None:
                    break
                count = saved
                print("已保存第 {} 个点，撤爪前后码中心相差 {:.2f} 毫米。"
                      .format(count, record["recheck_delta_mm"]), flush=True)
            except RetryPoint as error:
                print("本次未写入。{}".format(error), flush=True)
    except (EOFError, KeyboardInterrupt):
        print("已退出，保留已保存的点。")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-pairs", type=Path, help="额外的同一坐标系参考记录，用于识别明显错位")
    p.add_argument("--count", type=int, help="总点数，包括已有点")
    p.add_argument("--camera-frame", default="camera_color_optical_frame")
    p.add_argument("--base-frame", default=BASE_FRAME, choices=[BASE_FRAME])
    p.add_argument("--ee-frame", default=EE_FRAME, choices=[EE_FRAME])
    p.add_argument("--topic", default="/block_target/camera")
    p.add_argument("--joint-topic", default="/px100/joint_states")
    p.add_argument("--tcp-offset-mm", type=float, nargs=3, default=[0., 0., 0.], metavar=("X", "Y", "Z"),
                   help="接触点相对于 EE 原点的位移，在 EE 坐标轴下，以毫米计")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--stability-mm", type=float, default=2.)
    p.add_argument("--joint-stability-deg", type=float, default=0.5)
    p.add_argument("--recheck-mm", type=float, default=3., help="撤爪前后码中心允许的最远位移")
    p.add_argument("--max-age", type=float, default=0.5)
    p.add_argument("--max-gap", type=float, default=0.5)
    p.add_argument("--timeout", type=float, default=12.)
    args = p.parse_args()
    args.offset = np.asarray(args.tcp_offset_mm, dtype=float) / 1000
    if not np.isfinite(args.offset).all():
        p.error("TCP 偏移必须是有限数值")
    if (not args.camera_frame or args.camera_frame.startswith("/") or args.camera_frame in (BASE_FRAME, EE_FRAME)
            or any(c.isspace() for c in args.camera_frame)):
        p.error("请提供相机光学坐标系名称")
    if args.samples < 3 or (args.count is not None and args.count < 1):
        p.error("每组至少 3 帧，目标点数必须为正整数")
    if any(not math.isfinite(v) or v <= 0 for v in (
            args.stability_mm, args.joint_stability_deg, args.recheck_mm, args.max_age, args.max_gap, args.timeout)):
        p.error("时间和容差必须为有限正数")
    try:
        run(args)
    except (ValueError, OSError, ImportError, TypeError) as error:
        p.exit(1, "采集已停止：{}\n".format(error))


if __name__ == "__main__":
    main()
