#!/usr/bin/env python3
"""交互式 EE 对点标定总入口，读取采集参数、记录对应点、拟合并可预览。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
通过 PX100 末端手动对点标定固定相机，采集后可预览 4 cm 侧贴码方块的抓取坐标。
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np

from calibrate_live import HERE, POINT, preview, start_vision


def read_rows(path, args):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list):
        raise ValueError("{} 应为坐标对数组。".format(path))
    for number, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or row.get("method") != "px100_measured_ee"
                or row.get("tcp_offset_applied") is not True
                or row.get("base_frame") != args.base_frame or row.get("camera_frame") != args.camera_frame
                or row.get("ee_frame") != args.ee_frame or row.get("topic") != POINT
                or row.get("joint_topic") != "/px100/joint_states"):
            raise ValueError("{} 第 {} 条的采点方法或坐标系与当前设置不符，请检查文件。".format(path, number))
        for key in ("cam", "base", "tcp_offset_m"):
            value = np.asarray(row.get(key), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("{} 第 {} 条的 {} 坐标无效。".format(path, number, key))
    return rows


def resolve_offset(requested, rows):
    if rows:
        stored = np.asarray(rows[0]["tcp_offset_m"]) * 1000.
        if any(not np.allclose(np.asarray(row["tcp_offset_m"]) * 1000., stored, atol=1e-5, rtol=0)
               for row in rows):
            raise ValueError("已有坐标对使用了不同的 TCP 偏移，请检查测量数据。")
        if requested is not None and not np.allclose(requested, stored, atol=1e-5, rtol=0):
            raise ValueError("指定 TCP 与已保存的坐标对不一致。更换接触点时请在新目录采点。")
        print("续用已有记录的 EE→接触点偏移（毫米）：{}".format(stored.tolist()))
        return stored
    if requested is not None:
        return requested
    line = input("如果直接以 EE 坐标原点对准码面中心，请回车。使用指尖/探针时，输入 EE 坐标系内"
                 "从原点到接触点的已测偏移 dx dy dz（毫米）：").strip()
    offset = [float(v) for v in line.replace(",", " ").split()] if line else [0., 0., 0.]
    if len(offset) != 3 or not np.isfinite(offset).all():
        raise ValueError("TCP 偏移需要三个有限数值。")
    return offset


def collect(args, paths, offset):
    from ee_feedback import ensure_feedback

    with ExitStack() as stack:
        start_vision(stack, args)
        feedback = ensure_feedback(stack, robot_name="px100")
        print("已接入 PX100 反馈：{}。请按接下来的力矩状态提示操作。".format(feedback.source))
        # The feedback implementation owns the single local support/release prompt.
        if not feedback.release_arm():
            raise RuntimeError("四轴仍可能有保持力矩，已停止手动采点。已保存的点可续采。")
        print("手动对点时请托住机械臂；采完后将它放到有支撑的位置。")
        for path, goal, label in zip(paths, (args.train_count, args.check_count), ("训练", "独立验证")):
            if len(read_rows(path, args)) >= goal:
                continue
            print("{}采点：目标总数 {}。逐点移动方块到不同位置，使码面可见；"
                  "按采集器提示定位码面并用同一 EE 接触点对准黑框中心。"
                  .format(label, goal), flush=True)
            subprocess.run([sys.executable, str(HERE / "collect_ee.py"), "--output", str(path),
                            "--count", str(goal), "--camera-frame", args.camera_frame,
                            "--base-frame", args.base_frame, "--ee-frame", args.ee_frame,
                            "--tcp-offset-mm", *[str(float(v)) for v in offset]], check=True)
            if len(read_rows(path, args)) < goal:
                print("采点进度已保存至 {}。再次运行可继续。".format(path))
                return False
    return True


def optional_preview(args, rows, output):
    if args.no_preview:
        return
    print("要预览，请将机械臂放稳并把方块单独放回工作范围，保持侧码可见。")
    if args.table_z_mm is None:
        # base was recorded at the corrected contact point on the tag centre.
        z = np.asarray([row["base"][2] * 1000 for row in rows])
        mid = float(np.median(z))
        print("各采点的码中心高度中位数为 {:.1f} mm，范围 {:.1f} 至 {:.1f} mm。"
              .format(mid, z.min(), z.max()))
        if np.max(np.abs(z - mid)) > 5.0:
            print("各点高度差异较大；如需预览可添加 --table-z-mm 并提供实测桌面高度。")
            return
        height = args.marker_center_mm[1]
        answer = input("若所有采点的 4 cm 方块都平放在同一水平桌面，码中心距下沿均为 {:.1f} mm，"
                       "且从码面看距左沿为 {:.1f} mm，输入 y 使用估算桌面高度预览，回车跳过："
                       .format(height, args.marker_center_mm[0])).strip().lower()
        if answer not in ("y", "yes"):
            return
        args.table_z_mm = mid - height
        print("用于只读预览的基座系桌面高度为 {:.1f} mm。".format(args.table_z_mm))
    preview(args, output)


def run(args):
    paths = [Path.cwd() / "ee_pairs.json", Path.cwd() / "ee_check.json"]
    output = Path.cwd() / "camera_to_base.json"
    groups = [read_rows(path, args) for path in paths]
    print("固定相机，机械臂基座保持原位。目标是 4 cm 方块侧面 ArUco 码的黑框中心。")
    print("相机帧 {}，基座帧 {}，末端帧 {}。".format(args.camera_frame, args.base_frame, args.ee_frame))
    print("当前目录 {}。训练点 {}/{}，独立验证点 {}/{}。"
          .format(Path.cwd(), len(groups[0]), args.train_count, len(groups[1]), args.check_count), flush=True)
    offset = resolve_offset(args.tcp_offset_mm, groups[0] + groups[1])
    if len(groups[0]) < args.train_count or len(groups[1]) < args.check_count:
        print("训练点应覆盖抓取范围的前后、左右。验证时另选位置、重新对准。"
              "每次确认后记录光学坐标与实际关节反馈，两次读数之间方块保持静止。", flush=True)
        if not collect(args, paths, offset):
            return
    groups = [read_rows(path, args) for path in paths]
    print("根据实测接触点拟合外参，并检查拟合、留一及独立验证误差。", flush=True)
    # collect_ee has already applied the EE-frame offset at each measured pose.
    subprocess.run([sys.executable, str(HERE / "fit_camera.py"), str(paths[0]),
                    "--holdout", str(paths[1]), "--base-frame", args.base_frame,
                    "--camera-frame", args.camera_frame, "--output", str(output)], check=True)
    print("标定成功，已保存 {}。".format(output), flush=True)
    try:
        optional_preview(args, groups[0] + groups[1], output)
    except EOFError:
        print("输入已结束，标定结果已保存。")
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise RuntimeError("标定已保存；只读预览未完成：{}".format(exc)) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-count", type=int, default=6)
    parser.add_argument("--check-count", type=int, default=2)
    parser.add_argument("--camera-frame", default="camera_color_optical_frame")
    parser.add_argument("--base-frame", default="px100/base_link", choices=["px100/base_link"])
    parser.add_argument("--ee-frame", default="px100/ee_gripper_link", choices=["px100/ee_gripper_link"])
    parser.add_argument("--tcp-offset-mm", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
                        help="EE 坐标系内原点至接触点的偏移，缺省交互确认原点或指定值")
    parser.add_argument("--table-z-mm", type=float, help="实测桌面 Z，给出后可使用此值预览")
    parser.add_argument("--marker-center-mm", type=float, nargs=2, default=[20., 20.],
                        metavar=("LEFT", "BOTTOM"), help="码中心距侧面左/下边缘，4 cm 方块居中时为 20 20")
    parser.add_argument("--no-preview", action="store_true", help="拟合后结束")
    args = parser.parse_args()
    if (args.train_count < 4 or args.check_count < 2
            or args.tcp_offset_mm is not None and not np.isfinite(args.tcp_offset_mm).all()
            or args.table_z_mm is not None and not np.isfinite(args.table_z_mm)
            or not all(np.isfinite(v) and 0 <= v <= 40 for v in args.marker_center_mm)):
        parser.error("至少需要 4 个训练点和 2 个验证点；测量数值应有限，码中心边距在 0 至 40 mm 内。")
    def stop(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, stop)
    try:
        run(args)
    except (EOFError, KeyboardInterrupt):
        sys.exit("标定已中断，已保存的点可以续采。")
    except (ValueError, TypeError, OSError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        sys.exit("本次流程结束：{}".format(exc))


if __name__ == "__main__":
    main()
