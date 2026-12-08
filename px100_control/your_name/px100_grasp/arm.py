"""早期机械臂适配层，封装反馈新鲜度、关节到位、夹爪张闭和连接清理，夹爪采用 PWM。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
PX100 hardware adapter and the one-shot grasp sequence.
"""
from contextlib import contextmanager, nullcontext
import time
import numpy as np
from coordinates import JOINTS, LIMITS, forward, joint_plan, vector


def snapshot(bot, *, startup_wait_s=0.0):
    """读取新鲜的四关节角和左夹指位置；缺少、过期或无效反馈会抛错。"""
    node = bot.core if hasattr(bot.core, "get_clock") else bot.core.get_node()
    deadline = time.monotonic() + startup_wait_s
    while True:
        with getattr(bot.core, "js_mutex", nullcontext()):
            msg = bot.core.joint_states
            if msg is not None:
                ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
                values = dict(zip(msg.name, msg.position))
        if msg is not None:
            age = (node.get_clock().now().nanoseconds - ns) / 1e9
            if ns > 0 and -0.02 <= age < 0.35:
                break
        if time.monotonic() >= deadline:
            reason = "尚无消息" if msg is None else f"最近消息与当前时间相差 {age:.2f} 秒"
            raise RuntimeError(f"未收到新鲜关节反馈：{reason}。请检查 /px100/joint_states")
        time.sleep(.02)  # Outside the lock: allow the SDK spin thread to refresh the cache.
    if not all(k in values and np.isfinite(values[k]) for k in (*JOINTS, "left_finger")):
        raise RuntimeError("缺少四轴或左夹指的编码器反馈")
    return ns, np.array([values[k] for k in JOINTS]), values["left_finger"]


class Arm:
    """旧 PWM 夹爪机械臂适配器，维护限位、反馈检查及运动配置。"""
    def __init__(self, bot, cfg):
        self.bot, self.cfg = bot, cfg
        info = bot.arm.group_info
        if (tuple(info.joint_names) != JOINTS or info.profile_type != "time"
                or info.mode != "position"):
            raise ValueError("需要标准 PX100 的四轴位置模式和 time 运动曲线")
        lo, hi = vector(info.joint_lower_limits, 4), vector(info.joint_upper_limits, 4)
        self.limits = np.column_stack((np.maximum(lo, LIMITS[:, 0]), np.minimum(hi, LIMITS[:, 1])))
        self.velocity = vector(info.joint_velocity_limits, 4)
        self.finger_commanded = False
        self.lower = bot.gripper.left_finger_lower_limit
        self.upper = bot.gripper.left_finger_upper_limit

    def plan(self, goals, approach_only=False):
        _, start, _ = snapshot(self.bot)
        commanded = joint_plan(goals[:1] if approach_only else goals,
                               self.cfg["home_joints_deg"], start, self.limits,
                               return_home=not approach_only)
        for a, b in zip([start, *commanded[:-1]], commanded):
            peak = abs(b - a) / (self.cfg["move_time_s"] - self.cfg["accel_time_s"])
            if np.any(peak > self.velocity):
                raise ValueError("所选运动时间过短，请增大 arm.move_time_s")
        return commanded

    def move(self, name, target):
        print(f"移动到{name}，关节角 {np.degrees(target).round(1)}°", flush=True)
        snapshot(self.bot)
        self.bot.arm.capture_joint_positions()
        sent = self.bot.arm.set_joint_positions(target.tolist(), moving_time=self.cfg["move_time_s"],
                                                 accel_time=self.cfg["accel_time_s"], blocking=False)
        if not sent:
            raise RuntimeError(f"驱动拒绝{name}")
        end = time.monotonic() + self.cfg["move_time_s"] + 2
        last_stamp, frames = 0, 0
        while time.monotonic() < end:
            stamp, actual, _ = snapshot(self.bot)
            if stamp != last_stamp:
                last_stamp = stamp
                reached = (max(abs(actual - target)) <= np.radians(1.5)
                           and np.linalg.norm(forward(actual) - forward(target)) <= 4)
                frames = frames + 1 if reached else 0
                if frames >= 3:
                    print(f"{name}已到位，EE 实测 {forward(actual).round(1)} mm", flush=True)
                    return
            time.sleep(.03)
        raise RuntimeError(f"{name}未到位，检查驱动力矩、负载及反馈")

    def stop_fingers(self):
        if self.finger_commanded:
            from interbotix_xs_msgs.msg import JointSingleCommand
            self.bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=0.0))
            self.finger_commanded = False

    def open(self, tolerance_m=0.001):
        start = snapshot(self.bot)[2]
        goal = self.upper - tolerance_m
        if start >= goal:
            return start
        best = start
        started = last_progress = next_report = time.monotonic()
        deadline = started + 12.0
        self.finger_commanded = True
        try:
            self.bot.gripper.release(delay=0.0)
            while True:
                opening = snapshot(self.bot)[2]
                if opening >= goal:
                    return opening
                now = time.monotonic()
                if now >= next_report:
                    print(f"张爪 {now-started:.1f} 秒，估算开口 {2000*opening:.1f} mm", flush=True)
                    next_report = now + 1.0
                if opening >= best + 0.0001:
                    best, last_progress = opening, now
                if now - last_progress >= 4.0 or now >= deadline:
                    reason = "连续 4 秒开口无明显增加" if now - last_progress >= 4.0 else "张开已满 12 秒"
                    raise RuntimeError(f"{reason}。编码器估算开口从 {2000*start:.1f} 到 "
                                       f"{2000*opening:.1f} mm，全开目标 {2000*self.upper:.1f} mm")
                time.sleep(.04)
        finally:
            self.stop_fingers()

    def close(self):
        start = snapshot(self.bot)[2]
        self.finger_commanded = True
        self.bot.gripper.grasp(delay=0.0)
        end = time.monotonic() + 2.5
        history = []
        while time.monotonic() < end:
            stamp, _, pos = snapshot(self.bot)
            if pos <= self.lower + .001:
                self.stop_fingers()
                return False
            if not history or stamp != history[-1][0]:
                history.append((stamp, pos))
                history = [row for row in history if stamp - row[0] <= 600_000_000]
                if (stamp - history[0][0] >= 350_000_000 and start - pos > .001
                        and np.ptp([row[1] for row in history]) < .0005):
                    return True
            time.sleep(.035)
        raise RuntimeError("夹爪未形成稳定的接触读数，已取消后续运动")


@contextmanager
def connect(cfg):
    """创建旧版含 PWM 夹爪的控制连接，作为上下文管理器使用并在退出时清理。"""
    from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
    bot = InterbotixManipulatorXS(robot_model="px100", robot_name=cfg["robot_name"],
                                 moving_time=cfg["move_time_s"], accel_time=cfg["accel_time_s"],
                                 gripper_pressure=cfg["gripper_pressure"])
    if hasattr(bot, "shutdown"):  # SDK installed on the user's Humble robot
        shutdown = bot.shutdown
    else:
        from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
        robot_startup(bot.get_node())
        shutdown = lambda: robot_shutdown(bot.get_node())
    try:
        arm = Arm(bot, cfg)
        try:
            print("等待机械臂驱动的新鲜关节反馈……", flush=True)
            snapshot(bot, startup_wait_s=3.0)
            yield arm
        finally:
            arm.stop_fingers()
    finally:
        shutdown()


def execute(arm, goals, mode, recheck):
    """按旧规划执行接近、夹取和返回，依赖 Arm 的反馈检查。"""
    path = arm.plan(goals, approach_only=(mode == "approach"))
    recheck()
    if mode == "approach":
        arm.move(goals[0].name, path[0])
        return
    arm.open()
    arm.move(goals[0].name, path[0])
    recheck()  # Allow camera occlusion only after the final approach starts.
    arm.move(goals[1].name, path[1])
    contact = arm.close()
    print("夹指停在中间，有接触迹象。" if contact else "夹指已合到底，判为空夹。", flush=True)
    arm.move(goals[2].name, path[2])
    arm.move("Home", path[3])
    if contact:
        delay = arm.cfg["home_hold_s"]
        print(f"已到 Home，{delay:g} 秒后夹爪驱动输出归零。", flush=True)
        time.sleep(delay)
    return contact
