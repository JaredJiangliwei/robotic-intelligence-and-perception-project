#!/usr/bin/env python3
"""固定相机点对标定入口，管理观测进程、交互采集、拟合和预览，可能启停相机子进程。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
在固定相机下采集码面中心的坐标对，拟合光学坐标到 PX100 基座的变换。
"""

import argparse
import contextlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from collect_pairs import read_records


HERE = Path(__file__).resolve().parent
COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"
INFO = "/camera/camera/color/camera_info"
POINT = "/block_target/camera"

def enable_registered_depth(stack, camera="/camera/camera"):
    """Configure an existing driver for the duration of this RGB-D session."""
    for key in ("enable_depth", "align_depth.enable", "enable_sync"):
        cmd = ["ros2", "param"]
        current = subprocess.run(cmd + ["get", camera, key], capture_output=True,
                                 text=True, timeout=8, check=True)
        value = current.stdout.strip().lower()
        if value.endswith("true"):
            continue
        if not value.endswith("false"):
            raise RuntimeError("无法读取相机参数 {}，返回 {}".format(key, current.stdout.strip()))
        change = subprocess.run(cmd + ["set", camera, key, "true"], capture_output=True,
                                text=True, timeout=12, check=True)
        if "successful" not in change.stdout.lower():
            raise RuntimeError("相机拒绝启用 {}：{}".format(key, change.stdout.strip()))
        stack.callback(subprocess.run, cmd + ["set", camera, key, "false"],
                       capture_output=True, timeout=12)
        print("已为本次测试启用相机参数 {}。".format(key), flush=True)


@contextlib.contextmanager
def own_process(command):
    # The camera launch process and its driver share this dedicated process group.
    with tempfile.TemporaryFile(mode="w+b") as log:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            yield proc
        except Exception:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 1600))
            print(log.read().decode("utf-8", errors="replace"), file=sys.stderr)
            raise
        finally:
            for sig, wait in ((signal.SIGINT, 6), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                end = time.monotonic() + wait
                while time.monotonic() < end:
                    proc.poll()
                    try:
                        os.killpg(proc.pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.1)
                else:
                    continue
                break
            proc.wait(timeout=3)


def start_vision(stack, args, calibration=None):
    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CameraInfo

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    stack.callback(rclpy.shutdown)
    node = rclpy.create_node("fixed_camera_calibration_session")
    stack.callback(node.destroy_node)
    private = "/px100_calibration_preview_{}".format(os.getpid())
    point_topic = POINT if calibration is None else private + "/camera"
    info_frame = []
    point_frame = []
    def received_info(msg):
        info_frame[:] = [msg.header.frame_id]

    node.create_subscription(CameraInfo, INFO, received_info, qos_profile_sensor_data)

    def received_point(msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        age = (node.get_clock().now().nanoseconds - stamp) / 1e9
        if -0.05 <= age < 0.5:
            point_frame[:] = [msg.header.frame_id]

    node.create_subscription(PointStamped, point_topic, received_point, qos_profile_sensor_data)
    children = []

    def wait_for(condition, timeout, error):
        end = time.monotonic() + timeout
        while not condition():
            if any(p.poll() is not None for p in children):
                raise RuntimeError("本次启动的视觉进程提前退出。")
            if time.monotonic() >= end:
                raise RuntimeError(error)
            rclpy.spin_once(node, timeout_sec=0.15)

    # DDS discovery is asynchronous. Give an existing driver time to announce.
    discover_end = time.monotonic() + 2.5
    while time.monotonic() < discover_end:
        rclpy.spin_once(node, timeout_sec=0.1)
    names = node.get_node_names_and_namespaces()
    present = any(node.count_publishers(t) for t in (COLOR, DEPTH, INFO))
    if not present:
        camera_nodes = [ns + "/" + n for n, ns in names if n != node.get_name()
                        and ("camera" in n.lower() or "realsense" in n.lower())]
        camera_topics = [t for t, _ in node.get_topic_names_and_types()
                         if t.endswith("/color/image_raw") and node.count_publishers(t)]
        if camera_nodes or camera_topics:
            raise RuntimeError("发现已有相机进程或彩色图像话题 {}。请核对话题名与默认相机命名空间。"
                               .format(camera_nodes + camera_topics))
        print("临时启动 RealSense 彩色图、深度配准和同步。", flush=True)
        children.append(stack.enter_context(own_process(
            ["ros2", "launch", "realsense2_camera", "rs_launch.py",
             "enable_color:=true", "enable_depth:=true", "enable_sync:=true", "align_depth.enable:=true"])))
    elif not node.count_publishers(DEPTH):
        enable_registered_depth(stack)
    wait_for(lambda: info_frame and all(node.count_publishers(t) for t in (COLOR, DEPTH, INFO)),
             28, "相机未就绪。检查 USB 连接、彩色图、CameraInfo 和对齐深度话题，以及 align_depth.enable。")
    if info_frame[0] != args.camera_frame:
        raise ValueError("实测 CameraInfo 帧为 {}，与 --camera-frame {} 不符。".format(info_frame[0], args.camera_frame))
    count = node.count_publishers(point_topic)
    if count > 1 or (calibration is not None and count):
        raise RuntimeError("{} 上有多个发布者，请保留用于这个目标码的一个。".format(POINT))
    if not count:
        print("启动码定位，使用 DICT_4X4_50、ID 0。", flush=True)
        cmd = [sys.executable, str(HERE / "block_target.py"), "--ros-args", "-p", "base_frame:="+args.base_frame]
        if calibration is not None:
            cmd += ["-p", "calibration_file:=" + str(calibration), "-r", "__node:=" + private.strip("/")]
            for suffix in ("camera", "base", "marker_pose_base"):
                cmd += ["-r", "/block_target/{0}:={1}/{0}".format(suffix, private)]
        children.append(stack.enter_context(own_process(cmd)))
    else:
        print("复用已有的 /block_target/camera 发布者，请确认它跟踪当前方块的码。", flush=True)
    print("请把侧面的码朝向相机并保持可见，正在等候新的定位点（最多 25 秒）。", flush=True)
    wait_for(lambda: bool(point_frame), 25, "未收到新鲜的码位置。请检查码的可见性、ID、对齐深度和光线，再重试。")
    if point_frame[0] != args.camera_frame:
        raise ValueError("定位话题使用 {}，与相机光学帧 {} 不符。".format(point_frame[0], args.camera_frame))
    return private + "/marker_pose_base"


def preview(args, calibration):
    table = args.table_z_mm
    if table is None:
        if not sys.stdin.isatty() and not args.preview:
            return
        raw = input("可选：输入实测桌面相对基座的 Z（毫米）以预览抓取坐标，直接回车结束：").strip()
        if not raw:
            return
        table = float(raw)
    if not math.isfinite(table):
        raise ValueError("桌面高度须为有限数值。")
    offsets = args.marker_center_mm
    if offsets is None:
        if not sys.stdin.isatty():
            raise ValueError("请提供 --marker-center-mm 左边距 下边距（毫米），侧面居中时为 20 20。")
        measured = input("从正面看侧码，输入码中心到方块左边、下边的实测距离（毫米），"
                         "例如居中时 20 20；直接回车跳过预览：").strip()
        if not measured:
            return
        offsets = [float(s) for s in measured.replace(",", " ").split()]
    if len(offsets) != 2 or not all(math.isfinite(v) and 0 <= v <= 40 for v in offsets):
        raise ValueError("4 cm 方块的两个边距都应在 0 至 40 mm 之间。")
    with contextlib.ExitStack() as stack:
        pose_topic = start_vision(stack, args, calibration)
        subprocess.run([sys.executable, str(HERE / "pick_block.py"), "--mode", "preview",
                        "--table-z-mm", str(table), "--marker-from-left-mm", str(offsets[0]),
                        "--marker-from-bottom-mm", str(offsets[1]), "--pose-topic", pose_topic,
                        "--base-frame", args.base_frame, "--timeout-s", "20"], check=True, timeout=35)


def run(args):
    pairs, checks, output = (Path.cwd() / name for name in ("pairs.json", "check.json", "camera_to_base.json"))
    def count(path):
        return len(read_records(path, args.camera_frame, args.base_frame, POINT))

    training, holdout = count(pairs), count(checks)
    print("采点的相机光学帧为 {}，基座帧为 {}。".format(args.camera_frame, args.base_frame))
    print("保持相机与基座相对静止。请对照机器人的 TF/URDF 确认基座原点与轴向；"
          "标准 PX100 的 X 向前、Y 向左、Z 向上，基座原点高度按实机坐标系测量。")
    print("每次移动 4 cm 方块后，量出侧面黑色码框中心相对基座原点的 x y z，按毫米输入。"
          "桌面与基座原点的高度差需要实测；码面中心的高度由实际粘贴位置决定。")
    print("训练点在抓取范围的前后和左右分散布置；验证点另选位置单独测量。每次输入坐标后让方块保持静止。")
    print("当前目录 {}。训练点已有 {} 个，独立验证点已有 {} 个。".format(Path.cwd(), training, holdout), flush=True)
    if training < args.train_count or holdout < args.check_count:
        with contextlib.ExitStack() as stack:
            start_vision(stack, args)
            for name, path, goal, minimum in [("训练", pairs, args.train_count, 4),
                                              ("独立验证", checks, args.check_count, 2)]:
                if count(path) < goal:
                    print("开始{}采点，目标共 {} 个。每次输入 x y z（毫米），输入 q 结束本组。"
                          .format(name, goal), flush=True)
                    subprocess.run([sys.executable, str(HERE / "collect_pairs.py"), "--output", str(path),
                                    "--count", str(goal), "--camera-frame", args.camera_frame,
                                    "--base-frame", args.base_frame, "--topic", POINT], check=True)
                if count(path) < minimum:
                    raise ValueError("{}点少于 {} 个。已采点保存在 {}，再次运行可继续。".format(name, minimum, path))
    print("开始拟合并检查独立验证点的误差。", flush=True)
    subprocess.run([sys.executable, str(HERE / "fit_camera.py"), str(pairs),
                    "--holdout", str(checks), "--base-frame", args.base_frame,
                    "--camera-frame", args.camera_frame, "--output", str(output)], check=True)
    print("标定结果已写入 {}。请根据实测误差判断是否满足夹持余量。".format(output))
    try:
        preview(args, output)
    except EOFError:
        print("预览输入已结束，标定结果已保存。")
    except (ValueError, RuntimeError, OSError, ImportError, subprocess.SubprocessError) as exc:
        raise RuntimeError("标定文件已保存；只读预览未完成：{}".format(exc)) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-frame", default="camera_color_optical_frame")
    parser.add_argument("--base-frame", default="px100/base_link")
    parser.add_argument("--train-count", type=int, default=6, help="训练点目标总数，含已有记录")
    parser.add_argument("--check-count", type=int, default=2, help="独立验证点目标总数，含已有记录")
    parser.add_argument("--preview", action="store_true", help="标定后询问实测桌面 Z 并预览；交互终端默认询问")
    parser.add_argument("--table-z-mm", type=float, help="桌面相对基座的实测 Z，给出后运行只读预览")
    parser.add_argument("--marker-center-mm", type=float, nargs=2, metavar=("LEFT", "BOTTOM"),
                        help="侧码中心到方块左、下边界的实测毫米数")
    args = parser.parse_args()
    if args.train_count < 4 or args.check_count < 2:
        parser.error("至少需要 4 个训练点和 2 个独立验证点")
    def stop(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is None:
            continue
        signal.signal(sig, stop)
    try:
        run(args)
    except KeyboardInterrupt:
        sys.exit("已中止，已保存的测量记录可续采。")
    except (OSError, ImportError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit("标定停止：{}".format(exc))


if __name__ == "__main__":
    main()
