#!/usr/bin/env python3
"""早期按示教路线抓取、搜索 pitch 的控制入口，依赖 px100_grasp 模块，包含 PWM 夹爪逻辑。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Follow the taught PX100 route to a stationary side marker, pinch, and return.
"""
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parent / "px100_grasp"
sys.path.insert(0, str(PROJECT))
from arm import connect, snapshot
from coordinates import Waypoint, forward, forward_segment, inverse, vector
from vision import camera

R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
T_MM = np.array([-46.5, 40.0, 297.3])
MAX_JOINT_SPEED_DEG_S = 16.0
STEP_S = 0.05
HOME = np.array([-0.0445, -0.2991, 0.7409, 1.0661])
TILT_DOWN = np.array([1.1014, -0.1549, 0.9050, 0.5246])
TILT_PRE = np.array([1.1106, -0.2700, -1.3790, 0.1166])
PRE = np.array([0, -0.1979, -1.3775, 0.1212])
OUTBOUND = [("TILT_DOWN", TILT_DOWN), ("TILT_PRE_GRASP", TILT_PRE), ("PRE_GRASP", PRE)]


def log(*values):
    print(*values, flush=True)


def target(obs):
    if obs["frame"] != "camera_color_optical_frame":
        raise ValueError("外参需要 camera_color_optical_frame")
    cam = vector(obs["position_m"], 3) * 1000
    base = R @ cam + T_MM
    log("camera XYZ (mm)", cam.round(2))
    log("px100/base_link XYZ (mm)", base.round(2))
    return base


def within_limits(q, arm):
    return np.all((q >= arm.limits[:,0]) & (q <= arm.limits[:,1]))


def duration(delta, arm):
    if not np.all(np.isfinite(arm.velocity) & (arm.velocity > 0)):
        raise ValueError("驱动返回的关节速度上限无效")
    seconds = arm.cfg["accel_time_s"] + np.max(abs(delta) / (0.8 * arm.velocity))
    return max(arm.cfg["move_time_s"], math.ceil(seconds * 10) / 10)


def move(name, q, arm):
    _, actual, _ = snapshot(arm.bot)
    delta = q - actual
    # Smoothstep's peak slope is 1.5. Bound each joint's commanded speed.
    speed = np.minimum(np.radians(MAX_JOINT_SPEED_DEG_S), 0.8 * arm.velocity)
    steps = max(1, math.ceil(1.5 * np.max(abs(delta) / speed) / STEP_S))
    arm.bot.arm.capture_joint_positions()
    log(f"{name}：分步移动，预计 {steps * STEP_S:.1f} 秒")
    for i in range(1, steps + 1):
        u = i / steps
        point = actual + delta * (u * u * (3 - 2 * u))
        sent = arm.bot.arm.set_joint_positions(point.tolist(), moving_time=0.1,
                                              accel_time=0.025, blocking=False)
        if not sent:
            raise RuntimeError(f"SDK 拒绝发送 {name} 的关节指令")
        time.sleep(STEP_S)
    time.sleep(0.1 - STEP_S)


def choose(arm, xyz):
    meters = xyz / 1000
    # Elevation is negative below horizontal; the SDK uses positive pitch there.
    for elevation_deg in range(-90, 91):
        degrees = -elevation_deg
        pitch = math.radians(degrees)
        try:
            guess = inverse(Waypoint("码中心", xyz, xyz, degrees), PRE, arm.limits)
        except ValueError:
            continue
        q, ok = arm.bot.arm.set_ee_pose_components(
            x=float(meters[0]), y=float(meters[1]), z=float(meters[2]),
            roll=0.0, pitch=pitch, custom_guess=guess.tolist(), execute=False)
        if ok:
            q = vector(q, 4)
            if (within_limits(q,arm) and forward_segment(PRE,q)
                    and np.linalg.norm(forward(q)-xyz) <= 2
                    and abs(sum(q[1:])-pitch) <= math.radians(1)):
                log(f"选定抓取 XYZ (mm) {xyz.round(2)}，抓取仰角 {elevation_deg:+d}°，roll=0 rad，SDK pitch={pitch:.5f} rad ({degrees:+d}°)")
                log("抓取关节角 (rad)", q.round(5))
                return q
    raise ValueError("从朝下到朝上均未找到可用抓姿")


def check_torque(reader):
    from interbotix_xs_msgs.srv import RegisterValues
    client = reader.node.create_client(RegisterValues, "/px100/get_motor_registers")
    off = []
    try:
        if not client.wait_for_service(timeout_sec=2):
            raise RuntimeError("无法读取驱动力矩状态")
        for kind, name, count in (("group","arm",4), ("single","gripper",1)):
            future = client.call_async(RegisterValues.Request(cmd_type=kind, name=name, reg="Torque_Enable"))
            reader.executor.spin_until_future_complete(future, timeout_sec=2)
            if not future.done() or len(future.result().values) != count:
                raise RuntimeError(f"未收到完整的 {name} 力矩状态")
            values = list(future.result().values)
            log(name, "力矩状态", values)
            if values != [1] * count:
                off.append(name)
    finally:
        reader.node.destroy_client(client)
    if off:
        raise RuntimeError("尚未上力：" + "、".join(off) + "。请在现场确认后上力，再运行。")


def release(arm):
    arm.finger_commanded = True
    arm.bot.gripper.release()
    arm.stop_fingers()
    log(f"张开指令结束，编码器估算开口 {snapshot(arm.bot)[2] * 2000:.1f} mm")


def cycle(arm, xyz, recheck):
    inbound = [*reversed(OUTBOUND), ("HOME", HOME)]
    for name,q in [*OUTBOUND, ("HOME", HOME)]:
        if not within_limits(q,arm):
            raise ValueError(f"示教点 {name} 超出关节角限位")
    # The SDK checks its current profile even for execute=False, relative to
    # the current joint commands rather than the upcoming PRE waypoint.
    arm.bot.arm.set_trajectory_time(moving_time=duration(arm.limits[:,1]-arm.limits[:,0],arm),
                                    accel_time=arm.cfg["accel_time_s"])
    grasp = choose(arm, xyz)
    recheck()
    for name,q in OUTBOUND:
        log(name, "目标关节 (rad)", q)
        move(name,q,arm)
    log("张开夹爪")
    release(arm)
    move("码中心", grasp, arm)
    log("闭合夹爪")
    arm.finger_commanded = True
    arm.bot.gripper.grasp()
    for name,q in inbound:
        log(name, "返回关节 (rad)", q)
        move(name,q,arm)
    log(f"HOME 指令等待结束，保持夹力 {arm.cfg['home_hold_s']} 秒后夹爪输出归零")
    time.sleep(arm.cfg["home_hold_s"])
    return True


def main():
    os.environ.setdefault("ROS_DOMAIN_ID","23")
    cfg=json.loads((PROJECT/"settings.json").read_text())
    settings=dict(cfg["arm"],robot_name="px100",move_time_s=5.,accel_time_s=1.)
    if sys.argv[1:] == ["--open-only"]:
        with connect(settings) as arm:
            release(arm)
        return True
    if sys.argv[1:]:
        raise ValueError("可用参数为 --open-only，直接运行则执行抓取")
    log("等待静止的 0 号码；R =",R.tolist(),"t (mm) =",T_MM)
    with camera(cfg["vision"]) as reader:
        obs=reader.capture(need_normal=False)
        xyz=target(obs)
        if reader.node.count_publishers("/px100/joint_states") != 1:
            raise RuntimeError("请确认已开的 PX100 驱动在发布 /px100/joint_states")
        check_torque(reader)
        with connect(settings) as arm:
            return cycle(arm,xyz,lambda: reader.capture(need_normal=False,anchor=obs))


if __name__=="__main__":
    import fcntl
    try:
        with (PROJECT/".reach_marker.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise SystemExit(0 if main() else 2)
    except (RuntimeError,ValueError,OSError,ImportError) as exc:
        raise SystemExit(f"停止后续动作：{exc}")
