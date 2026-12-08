#!/usr/bin/env python3
"""早期侧贴码方块顶抓规划与执行入口，包含标定、反馈、悬停路径检查，使用旧夹爪控制。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Preview or perform one top-down PX100 grasp of a stationary, side-tagged block.
"""

import argparse
from collections import deque
import contextlib
import json
import math
import time

import numpy as np


UP = np.array([0., 0., 1.])
POSITION_TOL_MM = 4.0
MAX_AGE_S = 0.30


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preview", "hover", "pick"), default="preview")
    p.add_argument("--width-mm", type=float, default=40., help="Tagged face width")
    p.add_argument("--height-mm", type=float, default=40.)
    p.add_argument("--thickness-mm", type=float, default=40., help="Depth behind tagged face")
    p.add_argument("--marker-from-left-mm", type=float, help="Tag center, looking at its face")
    p.add_argument("--marker-from-bottom-mm", type=float)
    p.add_argument("--table-z-mm", type=float, required=True, help="Table Z in the arm base frame")
    p.add_argument("--tcp-forward-mm", type=float, help="Contact center offset along ee_gripper_link +X")
    p.add_argument("--tip-below-mm", type=float, help="Lowest fingertip below grasp center when vertical")
    p.add_argument("--hover-mm", type=float, default=45., help="Lift height from grasp center")
    p.add_argument("--gripper-min-mm", type=float, default=30., help="Measured fully closed gap")
    p.add_argument("--gripper-max-mm", type=float, default=74., help="Measured fully open gap")
    p.add_argument("--pose-topic", default="/block_target/marker_pose_base")
    p.add_argument("--robot-name", default="px100")
    p.add_argument("--base-frame", help="Defaults to <robot-name>/base_link")
    p.add_argument("--timeout-s", type=float, default=10., help="Time to wait for stable observations")
    a = p.parse_args(argv)
    if any(isinstance(v, float) and not math.isfinite(v) for v in vars(a).values()):
        p.error("All measurements must be finite")
    if min(a.width_mm, a.height_mm, a.thickness_mm, a.hover_mm, a.timeout_s) <= 0:
        p.error("Block dimensions, hover distance and observation timeout must be positive")
    if not 0 <= a.gripper_min_mm < a.gripper_max_mm:
        p.error("Expected 0 <= minimum gap < maximum gap")
    if a.tip_below_mm is not None and a.tip_below_mm < 0:
        p.error("--tip-below-mm must be nonnegative")
    if (a.marker_from_left_mm is None) != (a.marker_from_bottom_mm is None):
        p.error("Supply both marker center offsets, or omit both for a centered marker")
    if a.marker_from_left_mm is None:
        a.marker_from_left_mm = a.width_mm / 2
        a.marker_from_bottom_mm = a.height_mm / 2
    if not (0 <= a.marker_from_left_mm <= a.width_mm and 0 <= a.marker_from_bottom_mm <= a.height_mm):
        p.error("The marker center must lie on the tagged face")
    if a.mode != "preview" and (a.tcp_forward_mm is None or a.tip_below_mm is None):
        p.error("For motion, specify measured --tcp-forward-mm and --tip-below-mm (mm)")
    a.base_frame = a.base_frame or f"{a.robot_name}/base_link"
    if a.mode != "preview" and a.base_frame != f"{a.robot_name}/base_link":
        p.error("Motion requires the arm SDK's <robot-name>/base_link coordinate frame")
    return a


def marker_sample(msg):
    p, q = msg.pose.position, msg.pose.orientation
    position = np.array([p.x, p.y, p.z]) * 1000
    quat = np.array([q.x, q.y, q.z, q.w])
    if not np.isfinite(position).all() or not np.isclose(np.linalg.norm(quat), 1., atol=1e-3):
        raise ValueError("Invalid marker position or orientation")
    x, y, z, w = quat / np.linalg.norm(quat)
    normal = np.array([2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)])
    if abs(normal[2]) > math.sin(math.radians(12)):
        raise ValueError("Marker normal is not horizontal; place the tagged block upright")
    normal[2] = 0.
    return position, normal / np.linalg.norm(normal)


def consistent(a, b):
    return (np.linalg.norm(a[0] - b[0]) <= 3.
            and np.dot(a[1], b[1]) >= math.cos(math.radians(6)))


class Observations:
    def __init__(self, node, executor, args):
        from geometry_msgs.msg import PoseStamped
        self.node = node
        self.executor = executor
        self.args = args
        self.samples = deque(maxlen=5)
        self.reason = ""
        self.start_ns = 0
        self.sub = node.create_subscription(PoseStamped, args.pose_topic, self.receive, 5)

    def receive(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if stamp < self.start_ns:
            return
        try:
            if msg.header.frame_id != self.args.base_frame:
                raise ValueError(f"Expected {self.args.base_frame}, got {msg.header.frame_id}")
            age = (self.node.get_clock().now().nanoseconds - stamp) / 1e9
            if not -0.02 <= age < MAX_AGE_S:
                raise ValueError("Stale image timestamp")
            sample = marker_sample(msg)
        except ValueError as error:
            self.samples.clear()
            self.reason = str(error)
            return
        if self.samples:
            dt = (stamp - self.samples[-1][0]) / 1e9
            if dt <= 0.:
                return
            if dt > MAX_AGE_S or not all(consistent(sample, s) for _, s in self.samples):
                self.samples.clear()
                self.reason = "Marker moved or observations were interrupted"
        self.samples.append((stamp, sample))

    def collect(self, anchor=None):
        self.samples.clear()
        self.reason = "No fresh marker poses"
        self.start_ns = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + self.args.timeout_s
        while len(self.samples) < self.samples.maxlen:
            if time.monotonic() >= deadline:
                raise ValueError(f"{self.reason} on {self.args.pose_topic}")
            self.executor.spin_once(timeout_sec=0.1)
        positions, normals = zip(*(s for _, s in self.samples))
        normal = np.mean(normals, axis=0)
        result = np.median(positions, axis=0), normal / np.linalg.norm(normal)
        if anchor is not None and not all(consistent(anchor, s) for _, s in self.samples):
            raise ValueError("The target moved since the plan; start a new preview")
        return result


def make_plan(args, sample):
    marker, normal = sample
    right = np.cross(UP, normal)
    center = (marker + right * (args.width_mm / 2 - args.marker_from_left_mm)
              + UP * (args.height_mm / 2 - args.marker_from_bottom_mm)
              - normal * args.thickness_mm / 2)
    if abs(center[2] - args.height_mm / 2 - args.table_z_mm) > 5.:
        raise ValueError("Estimated block bottom differs from table Z by more than 5 mm")
    radius = np.linalg.norm(center[:2])
    if not 1 < radius <= 300:
        raise ValueError("Target lies outside PX100 nominal horizontal reach")
    jaw = np.array([-center[1], center[0], 0.]) / radius
    normal_component, right_component = abs(jaw @ normal), abs(jaw @ right)
    if max(normal_component, right_component) < math.cos(math.radians(10)):
        raise ValueError("Turn the block: its horizontal edges must align with the radial/tangential axes")
    span = args.thickness_mm * normal_component + args.width_mm * right_component
    if not args.gripper_min_mm + 2 < span < args.gripper_max_mm - 4:
        raise ValueError(f"Projected block width {span:.1f} mm does not fit measured gripper gaps")
    if args.tip_below_mm is not None:
        grasp_tip = center[2] - args.tip_below_mm
        if grasp_tip < args.table_z_mm + POSITION_TOL_MM + 3.:
            raise ValueError("Too little clearance between fingertip and table at grasp")
        if grasp_tip + args.hover_mm < center[2] + args.height_mm / 2 + POSITION_TOL_MM + 3.:
            raise ValueError("Hover fingertip must clear the top face of the block")
    return center, center + UP * args.hover_mm, span


def stated_pose(arm, target_mm, tolerance_mm=POSITION_TOL_MM):
    pose = np.asarray(arm.get_ee_pose())
    actual = pose[:3, 3] * 1000.
    radial = target_mm[:2] / np.linalg.norm(target_mm[:2])
    jaw_axis = np.array([-radial[1], radial[0], 0.])
    if (not np.isfinite(pose).all() or np.linalg.norm(actual - target_mm) > tolerance_mm
            or -pose[2, 0] < math.cos(math.radians(4))
            or abs(pose[:3, 1] @ jaw_axis) < math.cos(math.radians(4))):
        raise ValueError(f"Measured EE is not vertical at {target_mm.round(1)} mm; "
                         f"actual position {actual.round(1)} mm")
    return actual


def check_feedback(bot):
    core = bot.core
    state = core.joint_states
    stamp_ns = state.header.stamp.sec * 10**9 + state.header.stamp.nanosec
    node = core if hasattr(core, "get_clock") else core.get_node()
    age = (node.get_clock().now().nanoseconds - stamp_ns) / 1e9
    if not -0.02 <= age <= MAX_AGE_S:
        raise ValueError(f"Joint feedback is stale ({age:.2f} s)")
    return state


def measured_arm_joints(bot):
    state = check_feedback(bot)
    result = []
    for name in bot.arm.group_info.joint_names:
        index = bot.core.js_index_map.get(name)
        if (index is None or not 0 <= index < min(len(state.name), len(state.position))
                or state.name[index] != name or not math.isfinite(state.position[index])):
            raise ValueError(f"Missing or invalid encoder feedback for {name}")
        result.append(state.position[index])
    if len(result) != 4:
        raise ValueError("Expected encoder feedback for four PX100 arm joints")
    return np.array(result)


@contextlib.contextmanager
def manipulator(args):
    from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
    bot = InterbotixManipulatorXS(robot_model="px100", robot_name=args.robot_name,
                                 moving_time=3., accel_time=0.7)
    if hasattr(bot, "shutdown"):
        stop = bot.shutdown
    else:
        from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
        robot_startup(bot.get_node())
        stop = lambda: robot_shutdown(bot.get_node())
    try:
        yield bot
    finally:
        stop()


def preflight(bot, point_mm):
    xyz = (point_mm / 1000.).tolist()
    joints, ok = bot.arm.set_ee_pose_components(*xyz, roll=0., pitch=math.pi / 2, execute=False)
    if not ok or not np.isfinite(joints).all():
        raise ValueError(f"PX100 has no vertical IK solution at {point_mm.round(1)} mm")
    return list(joints)


def check_hover_path(bot, joints, center, args):
    import modern_robotics as mr
    arm = bot.arm
    start = measured_arm_joints(bot)
    description = arm.robot_des
    block_radius = math.hypot(args.width_mm, args.thickness_mm) / 2
    # Sample the existing joint-space approach for table and block clearance.
    # gap/2 bounds the downward component of a finger when the hand is tilted.
    for fraction in np.linspace(0., 1., 65):
        q = start + fraction * (np.asarray(joints) - start)
        pose = mr.FKinSpace(description.M, description.Slist, q)
        tcp = pose[:3, 3] * 1000 + pose[:3, 0] * args.tcp_forward_mm
        tip = tcp + pose[:3, 0] * args.tip_below_mm
        jaw = pose[:3, 1] * args.gripper_max_mm / 2
        low = min(tip[2], tcp[2]) - abs(jaw[2])
        if low < args.table_z_mm + 3.:
            raise ValueError("Hover approach crosses the table clearance; choose a clear raised start")
        near_block = np.linalg.norm(tip[:2] - center[:2]) < block_radius + args.gripper_max_mm / 2
        if near_block and low < center[2] + args.height_mm / 2 + 3.:
            raise ValueError("Hover approach crosses the block; choose a clear raised start")


def vertical(bot, goal_mm):
    check_feedback(bot)
    bot.arm.capture_joint_positions()
    dz = goal_mm[2] / 1000. - bot.arm.get_ee_pose()[2, 3]
    if not bot.arm.set_ee_cartesian_trajectory(z=float(dz), moving_time=2.0):
        raise ValueError("Vertical Cartesian trajectory was rejected")
    check_feedback(bot)
    stated_pose(bot.arm, goal_mm)


def move(args, observations, sample, center, hover):
    grasp_ee = center + UP * args.tcp_forward_mm
    hover_ee = hover + UP * args.tcp_forward_mm
    with manipulator(args) as bot:
        check_feedback(bot)
        hover_joints = preflight(bot, hover_ee)
        preflight(bot, grasp_ee)
        if args.mode == "hover":
            check_hover_path(bot, hover_joints, center, args)
            observations.collect(sample)
            check_feedback(bot)
            if not bot.arm.set_joint_positions(hover_joints, moving_time=3., accel_time=0.7):
                raise ValueError("Hover command rejected")
            check_feedback(bot)
            stated_pose(bot.arm, hover_ee)
            print("Verified hover. Confirm physical alignment before choosing pick.")
            return
        observations.collect(sample)
        check_feedback(bot)
        stated_pose(bot.arm, hover_ee)
        bot.gripper.release()
        finger_open = check_feedback(bot).position[bot.gripper.left_finger_index]
        if not math.isfinite(finger_open) or finger_open < bot.gripper.left_finger_upper_limit - 0.003:
            raise ValueError("Gripper did not reach its open position")
        observations.collect(sample)
        check_feedback(bot)
        stated_pose(bot.arm, hover_ee)
        vertical(bot, grasp_ee)
        bot.gripper.grasp()
        finger = check_feedback(bot).position[bot.gripper.left_finger_index]
        if not bot.gripper.left_finger_lower_limit + 0.001 < finger < finger_open - 0.001:
            raise ValueError("Finger feedback does not indicate contact with the block; lift cancelled")
        vertical(bot, hover_ee)
        print("Verified lift pose. Check that the block followed the fingers.")


def main():
    args = arguments()
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    # Keep the observer independent of both generations of SDK-managed executors.
    context = Context()
    rclpy.init(args=[], context=context)
    node = Node("px100_block_pick", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    try:
        observations = Observations(node, executor, args)
        sample = observations.collect()
        center, hover, span = make_plan(args, sample)
        print(json.dumps({"mode": args.mode, "frame": args.base_frame,
                          "tag_mm": sample[0].round(1).tolist(),
                          "outward_normal": sample[1].round(3).tolist(),
                          "grasp_center_mm": center.round(1).tolist(),
                          "hover_center_mm": hover.round(1).tolist(),
                          "projected_width_mm": round(float(span), 1)}), flush=True)
        if args.mode != "preview":
            move(args, observations, sample, center, hover)
    except ValueError as error:
        raise SystemExit(str(error))
    finally:
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()


if __name__ == "__main__":
    main()
