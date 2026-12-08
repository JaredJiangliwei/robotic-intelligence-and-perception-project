#!/usr/bin/env python3
"""人工输入基座坐标，配合相机观测采集点对，追加保存到标定文件。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
输入实测的基座坐标，采集固定相机标定点。
"""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from fit_camera import array, save_result


def base_in_meters(line):
    fields = line.replace(",", " ").replace("，", " ").split()
    return (array(fields, (3,), "Enter exactly three finite base coordinates in mm") / 1000).tolist()


def read_records(path, camera_frame, base_frame, topic):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list):
        raise ValueError("Existing output must be a JSON array of pairs")
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError("Invalid calibration record {}".format(number))
        if (row.get("camera_frame"), row.get("base_frame"), row.get("topic")) != (
                camera_frame, base_frame, topic):
            raise ValueError("Pair {} has different or unspecified frames/topic; use a separate output"
                             .format(number))
        array(row.get("base"), (3,), "base")
        cam = array(row.get("cam"), (3,), "cam")
        if cam[2] <= 0:
            raise ValueError("Invalid optical depth in pair {}".format(number))
    return rows


def append_record(path, record, limit=None):
    # On the Linux robot, serialize the short read/append/replace transaction
    # with other collectors in this directory. The kernel releases the lock on exit.
    import fcntl
    directory = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        rows = read_records(path, record["camera_frame"], record["base_frame"], record["topic"])
        if limit is not None and len(rows) >= limit:
            return None
        rows.append(record)
        save_result(path, rows)
        return len(rows)
    finally:
        os.close(directory)


class CaptureWindow:
    def __init__(self, args, start_ns):
        self.args = args
        self.samples = deque(maxlen=args.samples)
        self.last_stamp = start_ns
        self.status = "还没收到回车后拍摄的标签图像，请确认标签完整可见"

    def add(self, frame, stamp, xyz, now):
        if frame != self.args.camera_frame:
            raise ValueError("相机坐标系不匹配，预期 {!r}，收到 {!r}".format(self.args.camera_frame, frame))
        age = (now - stamp) / 1e9
        if stamp <= self.last_stamp or not 0 <= age <= self.args.max_age:
            self.status = "图像的时间戳过期、超前或重复，请检查相机时间"
            return None
        point = np.asarray(xyz, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all() or point[2] <= 0:
            self.samples.clear()
            self.status = "标签中心的深度或坐标无效"
            return None
        if self.samples and (stamp - self.last_stamp) / 1e9 > self.args.max_gap:
            self.samples.clear()
        self.last_stamp = stamp
        self.samples.append((stamp, point))
        self.status = "已收到 {} / {} 帧有效图像".format(len(self.samples), self.args.samples)
        if len(self.samples) != self.args.samples:
            return None
        points = np.stack([p for _, p in self.samples])
        center = np.median(points, axis=0)
        deviation = float(1000 * np.linalg.norm(points - center, axis=1).max())
        if deviation > self.args.stability_mm:
            self.status = "相机测量抖动 {:.2f} 毫米，请保持物块静止".format(deviation)
            return None
        return {"cam": center.tolist(), "camera_frame": frame, "base_frame": self.args.base_frame,
                "topic": self.args.topic, "samples": len(points), "max_deviation_mm": deviation,
                "first_stamp_ns": self.samples[0][0], "last_stamp_ns": stamp}


def run(args):
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    count = len(read_records(output, args.camera_frame, args.base_frame, args.topic))
    print("文件 {} 中已有 {} 个点。输入 q 并回车可以提前退出，已保存的点可供下次续采。"
          .format(output, count), flush=True)
    if args.count is not None and count >= args.count:
        print("已达到目标点数 {}，采集结束。".format(args.count))
        return

    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.qos import qos_profile_sensor_data

    rclpy.init(args=[])
    node = rclpy.create_node("collect_marker_calibration_pairs")
    window = None
    observation = None

    def on_point(msg):
        nonlocal observation
        if window is None or observation is not None:
            return
        stamp = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        xyz = [msg.point.x, msg.point.y, msg.point.z]
        observation = window.add(msg.header.frame_id, stamp, xyz, node.get_clock().now().nanoseconds)

    node.create_subscription(PointStamped, args.topic, on_point, qos_profile_sensor_data)
    try:
        while rclpy.ok():
            total = "" if args.count is None else "，共 {} 个".format(args.count)
            print("第 {} 个点{}。放稳物块，输入标签表面中心在基座 {} 下的 x y z 毫米坐标，"
                  "用空格分隔。回车后自动采 {} 帧。"
                  .format(count + 1, total, args.base_frame, args.samples), flush=True)
            line = input("> ").strip()
            if line.lower() in ("q", "quit", "exit"):
                break
            try:
                base = base_in_meters(line)
            except ValueError:
                print("请输入三个有限数值，依次为 x y z，单位毫米。")
                continue
            window = CaptureWindow(args, node.get_clock().now().nanoseconds)
            observation = None
            print("正在采集，请保持物块静止……", flush=True)
            deadline = time.monotonic() + args.timeout
            while rclpy.ok() and observation is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            if observation is None:
                print("本次采集失败，原因是{}。这个点尚未写入，可再次输入。".format(window.status))
            else:
                observation["base"] = base
                saved = append_record(output, observation, args.count)
                if saved is not None:
                    count = saved
                    print("已保存第 {} 个点，最大偏差 {:.2f} 毫米。"
                          .format(count, observation["max_deviation_mm"]), flush=True)
                if saved is None or (args.count is not None and count >= args.count):
                    print("已达到目标点数 {}，采集结束。".format(args.count))
                    break
            window = None
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON file to create or resume")
    parser.add_argument("--count", type=int, help="达到文件中的目标点数后自动退出，已有的点也计入")
    parser.add_argument("--camera-frame", required=True, help="exact optical frame in the camera header")
    parser.add_argument("--base-frame", default="px100/base_link", help="frame of the measured coordinates")
    parser.add_argument("--topic", default="/block_target/camera")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--stability-mm", type=float, default=2.0, help="maximum distance from median")
    parser.add_argument("--max-age", type=float, default=0.5, help="maximum age of each incoming point (s)")
    parser.add_argument("--max-gap", type=float, default=0.5, help="maximum interval between points (s)")
    parser.add_argument("--timeout", type=float, default=12.0, help="maximum time per acquisition (s)")
    args = parser.parse_args()
    if args.count is not None and args.count < 1:
        parser.error("--count 必须为正整数")
    frames = (args.camera_frame, args.base_frame)
    if frames[0] == frames[1] or any(not f or f.startswith("/") or
                                     any(c.isspace() for c in f) for f in frames):
        parser.error("specify distinct frame IDs without a leading slash or whitespace")
    limits = (args.stability_mm, args.max_age, args.max_gap, args.timeout)
    if args.samples < 3 or any(not math.isfinite(x) or x <= 0 for x in limits):
        parser.error("use at least three samples and positive, finite tolerance/time limits")
    try:
        run(args)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(1, "采集已停止，原因是 {}\n".format(error))


if __name__ == "__main__":
    main()
