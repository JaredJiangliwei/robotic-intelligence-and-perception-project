"""早期张爪并让 EE 接近静止码中心的单次运动入口，使用旧适配层。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Open the fingers and move the PX100 EE to the stationary side marker once.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from arm import connect, snapshot
from coordinates import Waypoint, inverse, vector
from vision import camera

HERE = Path(__file__).resolve().parent
R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
T_M = np.array([-0.031484098747, 0.036369904321, 0.265804081733+0.07])


def target_mm(obs):
    if obs["frame"] != "camera_color_optical_frame":
        raise ValueError("收到的位置不在指定的相机光学坐标系")
    return 1000 * (R @ vector(obs["position_m"], 3) + T_M)


def select_joints(xyz, start, limits, max_delta):
    candidates = []
    for pitch in range(-30, 31):
        try:
            q = inverse(Waypoint("码中心", xyz, xyz, pitch), start, limits)
        except ValueError:
            continue
        if np.all(abs(q - start) <= max_delta):
            candidates.append((np.linalg.norm(q-start) + .01*abs(pitch), q))
    if not candidates:
        raise ValueError("该点没有可用的前伸侧向姿态，请换一个方块位置。")
    return min(candidates, key=lambda v: v[0])[1]


def run():
    cfg=json.loads((HERE/"settings.json").read_text(encoding="utf-8-sig"))
    os.environ.setdefault("ROS_DOMAIN_ID", "23")
    with camera(cfg["vision"]) as reader:
        obs=reader.capture(need_normal=False)
        xyz=target_mm(obs)
        print("码中心在基座中的位置（毫米）",xyz.round(1),flush=True)
        if reader.node.count_publishers("/px100/joint_states") != 1:
            raise RuntimeError("当前 ROS 环境中没有唯一的 /px100/joint_states 发布者，请检查已开的机械臂驱动。")
        settings=dict(cfg["arm"],robot_name="px100",move_time_s=5.0,accel_time_s=1.0)
        with connect(settings) as arm:
            reader.capture(need_normal=False,anchor=obs)
            _,start,_=snapshot(arm.bot)
            q=select_joints(xyz,start,arm.limits,arm.velocity*4)
            print("正在张开夹爪",flush=True)
            arm.open()
            arm.move("码中心",q)
            print("完成，夹爪保持张开。",flush=True)


if __name__=="__main__":
    import fcntl
    try:
        with (HERE/".reach_marker.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    except BlockingIOError:
        sys.exit("已有一个到点任务正在运行")
    except (OSError,RuntimeError,ValueError) as e:
        sys.exit(f"已停止后续动作：{e}")
