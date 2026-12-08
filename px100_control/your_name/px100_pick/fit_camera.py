#!/usr/bin/env python3
"""用同一点的相机/基座对应坐标拟合刚体变换 p_base = R @ p_camera + t，单位 m，保存标定和误差。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Fit p_base = rotation @ p_optical + translation, using paired points in metres.

Each pair must describe the same physical point at rest. A probe touching the
tag centre needs its measured EE-to-tip offset in the EE frame. calib_manual.py
includes T for this correction. For calib_collect.py, whose rows omit T, supply
base coordinates already corrected to the contact point. Use distributed points
across the picking area; include multiple heights if the task spans heights.
Keep additional measured pairs aside for independent validation.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile

import numpy as np


def array(value, shape, label):
    """将输入转换为指定形状的有限浮点数组。"""
    data = np.asarray(value, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError("{} must have shape {} and finite values".format(label, shape))
    return data


def load_pairs(path, offset, base_frame=None, camera_frame=None):
    """读取标定对应点并统一字段格式，要求同一物理点的静止观测。"""
    with path.open(encoding="utf-8-sig") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError("{} must contain a nonempty JSON list of pairs".format(path))
    camera, base = [], []
    for index, record in enumerate(records, 1):
        label = "{} pair {}".format(path, index)
        if not isinstance(record, dict) or "cam" not in record or "base" not in record:
            raise ValueError("{} requires cam and base".format(label))
        for key, expected in (("base_frame", base_frame), ("camera_frame", camera_frame)):
            if expected and key in record and record[key] != expected:
                raise ValueError("{} uses {}={!r}; expected {!r}".format(
                    label, key, record[key], expected))
        cam = array(record["cam"], (3,), label + " cam")
        if cam[2] <= 0:
            raise ValueError("{} requires positive optical depth in metres".format(label))
        point = array(record["base"], (3,), label + " base")
        if offset is not None:
            if record.get("tcp_offset_applied"):
                raise ValueError("{} already includes the tool-to-contact offset".format(label))
            if "T" not in record:
                raise ValueError("{} requires the measured EE pose T for --tcp-offset-m".format(label))
            pose = array(record["T"], (4, 4), label + " T")
            rot = pose[:3, :3]
            if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-4)
                or not np.allclose(pose[:3, 3], point, atol=1e-5)):
                raise ValueError("{} has inconsistent EE pose or base origin".format(label))
            point = point + rot @ offset
        camera.append(cam)
        base.append(point)
    return np.asarray(camera), np.asarray(base)


def fit(camera, base, min_spread_mm):
    """通过刚体配准拟合相机到基座的旋转矩阵和平移向量，输入输出长度为 m。"""
    centered_camera = camera - camera.mean(axis=0)
    centered_base = base - base.mean(axis=0)
    for points in (centered_camera, centered_base):
        # The second principal standard deviation checks two independent axes;
        # valid table-top layouts can have zero spread along the third.
        spreads = np.linalg.svd(points, compute_uv=False) * (1000 / np.sqrt(len(points)))
        if spreads[1] < min_spread_mm:
            raise ValueError("second-axis spread {:.2f} mm below {:.2f} mm; "
                             "collect points across two directions".format(spreads[1], min_spread_mm))
    u, _, vt = np.linalg.svd(centered_camera.T @ centered_base)
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    rot = vt.T @ u.T
    return rot, base.mean(axis=0) - rot @ camera.mean(axis=0)


def metrics(errors_m):
    """计算点对变换后的残差统计。"""
    mm = 1000 * np.asarray(errors_m)
    return {"rms_mm": float(np.sqrt(np.mean(mm ** 2))), "max_mm": float(np.max(mm))}


def calibrate(camera, base, holdout, spread):
    """拟合并按代码中的误差与几何条件验证标定结果。"""
    if len(camera) < 4:
        raise ValueError("at least 4 spatially distributed pairs are needed for leave-one-out fitting")
    rot, trans = fit(camera, base, spread)
    errors = {"fit": metrics(np.linalg.norm(camera @ rot.T + trans - base, axis=1))}
    held_errors = []
    for index in range(len(camera)):
        train = np.arange(len(camera)) != index
        try:
            sub_rot, sub_trans = fit(camera[train], base[train], spread)
        except ValueError as exc:
            raise ValueError("omitting pair {}: {}".format(index + 1, exc)) from exc
        held_errors.append(np.linalg.norm(sub_rot @ camera[index] + sub_trans - base[index]))
    errors["leave_one_out"] = metrics(held_errors)
    # Rigid transforms preserve Euclidean distance between every pair of points.
    first, second = np.triu_indices(len(camera), k=1)
    cam_dist = np.linalg.norm(camera[first] - camera[second], axis=1)
    base_dist = np.linalg.norm(base[first] - base[second], axis=1)
    errors["pair_distance"] = metrics(abs(cam_dist - base_dist))
    if holdout is not None:
        test_cam, test_base = holdout
        for cam, point in zip(test_cam, test_base):
            duplicates = (camera == cam).all(axis=1) & (base == point).all(axis=1)
            if duplicates.any():
                raise ValueError("the holdout contains an exact copy of a training pair")
        errors["holdout"] = metrics(np.linalg.norm(test_cam @ rot.T + trans - test_base, axis=1))
    return rot, trans, errors


def quaternion_xyzw(r):
    # The largest eigenvector of this symmetric matrix is the unit quaternion;
    # this form also covers 180-degree rotations without a small-angle division.
    """将旋转矩阵转换为 ROS xyzw 四元数。"""
    xx, xy, xz, yx, yy, yz, zx, zy, zz = r.ravel()
    matrix = [[xx-yy-zz, xy+yx, xz+zx, zy-yz],
              [xy+yx, yy-xx-zz, yz+zy, xz-zx],
              [xz+zx, yz+zy, zz-xx-yy, yx-xy],
              [zy-yz, xz-zx, yx-xy, xx+yy+zz]]
    q = np.linalg.eigh(matrix)[1][:, -1]
    return -q if q[3] < 0 else q


def save_result(path, result):
    """保存外参、点对误差及标定元数据。"""
    with tempfile.NamedTemporaryFile("w", dir=str(path.parent), delete=False, encoding="utf-8") as tmp:
        temp_path = tmp.name
        try:
            json.dump(result, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
        except BaseException:
            tmp.close()
            os.unlink(temp_path)
            raise
    try:
        os.replace(temp_path, str(path))
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def main():
    """解析文件和误差参数后执行离线拟合。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", type=Path, help="training JSON from calib_collect.py or calib_manual.py")
    parser.add_argument("--base-frame", required=True, help="exact base frame ID")
    parser.add_argument("--camera-frame", required=True, help="exact optical frame ID used for cam values")
    parser.add_argument("--holdout", type=Path, help="separately measured pairs in the same format")
    parser.add_argument("--tcp-offset-m", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="EE-origin to contact point in EE axes; requires T in all rows")
    parser.add_argument("--min-spread-mm", type=float, default=10, help="min second-axis std (default 10 mm)")
    parser.add_argument("--max-rms-mm", type=float, default=5, help="point RMS limit (default 5 mm)")
    parser.add_argument("--max-error-mm", type=float, default=10, help="single point limit (default 10 mm)")
    parser.add_argument("--output", type=Path, help="write validated transform as JSON")
    parser.add_argument("--print-tf", action="store_true", help="also print the Humble static TF command")
    args = parser.parse_args()
    frames = [args.base_frame, args.camera_frame]
    if (frames[0] == frames[1] or any(not f or f.startswith("/") or
                                      any(ch.isspace() for ch in f) for f in frames)):
        raise ValueError("supply distinct frame IDs with no leading slash or whitespace")
    limits = [args.min_spread_mm, args.max_rms_mm, args.max_error_mm]
    if not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError("spread and error limits must be positive and finite")
    if args.output and any(args.output.resolve() == p.resolve() for p in (args.pairs, args.holdout) if p):
        raise ValueError("the output path must be distinct from your measurement files")
    offset = array(args.tcp_offset_m, (3,), "TCP offset") if args.tcp_offset_m is not None else None
    if offset is None:
        print("Using base points as measured. Include the EE-to-contact offset in these coordinates.")
    camera, base = load_pairs(args.pairs, offset, args.base_frame, args.camera_frame)
    holdout = load_pairs(args.holdout, offset, args.base_frame, args.camera_frame) if args.holdout else None
    rot, trans, errors = calibrate(camera, base, holdout, args.min_spread_mm)
    failed = []
    for name, values in errors.items():
        # A segment's length can change by the sum of both endpoint errors.
        factor = 2 if name == "pair_distance" else 1
        print("{}: RMS {:.3f} mm, max {:.3f} mm (limits {:.3f}, {:.3f} mm)".format(
            name, values["rms_mm"], values["max_mm"], factor*args.max_rms_mm, factor*args.max_error_mm))
        if (values["rms_mm"] > factor*args.max_rms_mm or
                values["max_mm"] > factor*args.max_error_mm):
            failed.append(name)
    if failed:
        raise ValueError("error limits exceeded for " + ", ".join(failed))
    if holdout is None:
        print("Independent measurement check pending. Use --holdout with separately measured pairs.")
    result = {"parent_frame": frames[0], "child_frame": frames[1], "rotation": rot.tolist(),
              "translation": trans.tolist(), "units": "m", "errors": errors,
              "training_count": len(camera), "holdout_count": 0 if holdout is None else len(holdout[0])}
    if args.output:
        save_result(args.output, result)
        print("Saved {}".format(args.output))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
    if args.print_tf:
        print("Before publishing check the TF tree. If the optical frame already has a parent, "
              "use the JSON directly or compose a base-to-camera-root transform.")
        names = ["x", "y", "z", "qx", "qy", "qz", "qw"]
        values = np.r_[trans, quaternion_xyzw(rot)]
        flags = " ".join("--{} {:.12g}".format(k, v) for k, v in zip(names, values))
        print("ros2 run tf2_ros static_transform_publisher {} --frame-id {} --child-frame-id {}".format(
            flags, shlex.quote(frames[0]), shlex.quote(frames[1])))


if __name__ == "__main__":
    try:
        main()
    except (OSError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        sys.exit("Calibration rejected: {}".format(exc))
