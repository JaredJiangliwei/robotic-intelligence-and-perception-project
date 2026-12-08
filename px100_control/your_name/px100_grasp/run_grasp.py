#!/usr/bin/env python3
"""早期模块化抓取入口，默认只读预览，按命令参数执行检测、路径预览和实际动作。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
PX100 fixed-camera side grasp. Run without arguments for a live, read-only preview.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from coordinates import joint_plan, make_waypoints, to_base, vector

HERE = Path(__file__).resolve().parent
MOTION = ("approach", "pick")


def inspect_plan(obs, extrinsics, cfg, mode):
    tag, normal = to_base(obs, extrinsics, cfg["arm"]["robot_name"] + "/base_link", motion=mode in MOTION)
    center, goals = make_waypoints(tag, normal, cfg["grasp"])
    print(f"基座系，单位 mm。码中心 {tag.round(1)}，方块中心 {center.round(1)}")
    for goal in goals:
        print(f"{goal.name}：夹持中心 {goal.tcp_mm.round(1)}，EE {goal.ee_mm.round(1)}，俯仰 {goal.pitch_deg:g}°")
    if mode in MOTION:
        return goals  # Arm.plan starts from measured joints and actual driver limits.
    home = cfg["arm"]["home_joints_deg"]
    joints = joint_plan(goals, home, np.radians(home))
    for name, q in zip([w.name for w in goals] + ["Home"], joints):
        print(f"  {name} 参考关节角 {np.degrees(q).round(1)}°")
    return goals


def validate(cfg):
    v, a = cfg["vision"], cfg["arm"]
    if (type(v["stable_frames"]) is not int or v["stable_frames"] < 2
            or min(vector([v["timeout_s"], v["depth_unit_m"]], 2)) <= 0):
        raise ValueError("检查 stable_frames（整数 ≥2）、timeout_s 和 depth_unit_m")
    duration, accel, pressure, hold = vector(
        [a[k] for k in ("move_time_s","accel_time_s","gripper_pressure","home_hold_s")], 4)
    if not (0 < accel <= duration / 2 and 0 <= pressure <= 1 and hold >= 0):
        raise ValueError("检查运动时间、加速时间、夹持力度和 Home 停留时间")
    vector(a["home_joints_deg"], 4)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["demo","detect","preview","approach","pick"],
                        nargs="?", default="preview")
    parser.add_argument("--config", type=Path, default=HERE / "settings.json")
    args = parser.parse_args()
    cfgpath = args.config.expanduser().resolve()
    cfg = json.loads(cfgpath.read_text(encoding="utf-8-sig"))
    validate(cfg)
    mode = args.mode
    if mode == "demo":
        obs = json.loads((HERE / "example_observation.json").read_text())
        print("离线回放上次观测；使用初步外参。相机坐标（m）", obs["position_m"])
        inspect_plan(obs, HERE / "preview_extrinsics.json", cfg, mode)
        return 0

    extrinsics = cfgpath.parent / Path(cfg["calibration_file"]).expanduser()
    if mode != "detect" and not extrinsics.is_file():
        if mode in MOTION:
            raise FileNotFoundError(f"缺少现场外参 {extrinsics}，请先标定；可用 preview 查看初步估计")
        print("尚无现场外参，使用随包初步标定预览。")
        extrinsics = HERE / "preview_extrinsics.json"
    from vision import camera
    with camera(cfg["vision"]) as reader:
        obs = reader.capture(need_normal=(mode != "detect"))
        print("相机光学坐标（m）", json.dumps(obs, ensure_ascii=False), flush=True)
        if mode == "detect":
            return 0
        print("使用外参文件", extrinsics.resolve())
        goals = inspect_plan(obs, extrinsics, cfg, mode)
        if mode in MOTION:
            from arm import connect, execute
            with connect(cfg["arm"]) as arm:
                contact = execute(arm, goals, mode, lambda: reader.capture(anchor=obs))
                if mode == "pick" and not contact:
                    return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except KeyboardInterrupt:
        sys.exit("已中断后续步骤。")
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit(f"未完成：{exc}")
