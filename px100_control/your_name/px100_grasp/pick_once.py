"""早期一次 RGB-D 侧面夹取并回 HOME，使用 px100_grasp 的反馈检查与 PWM 夹爪适配层。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
One RGB-D observation, one side pinch at the measured face, then Home.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np

from arm import connect, snapshot
from camera_to_base import BASE, transform
from coordinates import Waypoint, forward_segment, inverse, unit, vector
from run_grasp import validate
from vision import camera

HERE = Path(__file__).resolve().parent


def plan(point, start, home, limits, velocity, cfg):
    radial = unit([point[0], point[1], 0])
    raised = point - 12 * radial + [0, 0, 12]
    if not np.all((home >= limits[:, 0]) & (home <= limits[:, 1])):
        raise ValueError("Home 超出关节限位")
    max_step = velocity * (cfg["move_time_s"] - cfg["accel_time_s"])
    def choices(name, xyz, seed):
        for angle in sorted(range(-30, 31), key=abs):
            try:
                q = inverse(Waypoint(name, xyz, xyz, angle), seed, limits)
            except ValueError:
                continue
            if np.all(abs(q-seed) <= max_step):
                yield angle, q
    for pitch, grip in choices("码面夹点", point, start):
        for lift_pitch, lift in choices("退出抬升", raised, grip):
            if abs(lift_pitch-pitch) <= 10 and forward_segment(lift, home) and np.all(abs(lift-home)<=max_step):
                return grip, lift, home
    raise ValueError("当前位置没有可行的侧抓、抬升和回 Home 路线。")


def perform(arm, path, recheck):
    recheck()
    arm.open()
    arm.move("码面夹点", path[0])
    contact = arm.close()
    print("有夹持迹象" if contact else "空夹", flush=True)
    arm.move("退出抬升", path[1])
    arm.move("Home", path[2])
    if contact:
        time.sleep(arm.cfg["home_hold_s"])
    return contact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-estimate", action="store_true", help="允许用现场初步外参试抓")
    args = parser.parse_args()
    cfg = json.loads((HERE/"settings.json").read_text(encoding="utf-8-sig"))
    validate(cfg)
    name = cfg["arm"]["robot_name"]
    if BASE != name+"/base_link":
        raise ValueError("请核对机器人基座帧")
    path = HERE / Path(cfg["calibration_file"]).expanduser()
    if not path.is_file() and args.use_estimate:
        path = HERE/"preview_extrinsics.json"
    ext = json.loads(path.read_text(encoding="utf-8-sig"))
    if ext.get("preview_only") and not args.use_estimate:
        raise ValueError("此文件是初步外参，现场试抓须显式指定 --use-estimate")
    print("本次实机动作使用外参", path, flush=True)
    with camera(cfg["vision"]) as reader:
        obs = reader.capture(need_normal=False)
        xyz = transform(obs["position_m"], obs["frame"], ext)
        print("码中心 / 末端目标（基座毫米）：", xyz.round(1), flush=True)
        if not reader.node.count_publishers("/"+name+"/joint_states"):
            raise RuntimeError("请先启动 PX100 驱动：ros2 launch interbotix_xsarm_control xsarm_control.launch.py robot_model:=px100 use_rviz:=false")
        with connect(cfg["arm"]) as arm:
            _, start, _ = snapshot(arm.bot)
            home = np.radians(vector(arm.cfg["home_joints_deg"], 4))
            joints = plan(xyz, start, home, arm.limits, arm.velocity, arm.cfg)
            ok = perform(arm, joints, lambda: reader.capture(need_normal=False, anchor=obs))
            return 0 if ok else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
        raise SystemExit(str(exc))
