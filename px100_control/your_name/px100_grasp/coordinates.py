"""早期 PX100 四轴几何、外参转换、侧抓路径、正逆运动学和关节路线检查。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Camera-to-base transform and radial side grasp for a stock four-axis PX100.
"""
from dataclasses import dataclass
import json
import math
import numpy as np

JOINTS = ("waist", "shoulder", "elbow", "wrist_angle")
LIMITS = np.radians([[-179.99, 179.99], [-111, 107], [-121, 92], [-100, 123]])
UP = np.array([0., 0., 1.])


def vector(value, length):
    """转换并校验指定长度的有限数值向量。"""
    a = np.asarray(value, dtype=float)
    if a.shape != (length,) or not np.isfinite(a).all():
        raise ValueError(f"需要 {length} 个有限数值，收到 {value}")
    return a


def unit(value):
    """归一化有限非零三维向量，非法输入时抛错。"""
    v = vector(value, 3)
    length = np.linalg.norm(v)
    if length < 1e-8:
        raise ValueError("方向向量长度为零")
    return v / length


def to_base(observation, path, base_frame, motion=False):
    """根据外参将相机位置及表面法线转换到基座坐标，长度使用毫米。"""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data["parent_frame"] != base_frame or data["child_frame"] != observation["frame"]:
        raise ValueError("外参的 parent_frame / child_frame 与机械臂、相机帧不一致")
    if data.get("units", "m") != "m" or (motion and data.get("preview_only")):
        raise ValueError("运动需要以米为单位的现场外参，示例外参只用于预览")
    r = np.asarray(data["rotation"], dtype=float)
    if (r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-5)):
        raise ValueError("外参 rotation 必须是行列式为 +1 的正交旋转矩阵")
    xyz = vector(observation["position_m"], 3)
    if xyz[2] <= 0:
        raise ValueError("相机深度必须大于零")
    tag = 1000 * (r @ xyz + vector(data["translation"], 3))
    normal = r @ unit(observation["normal_camera"])
    if abs(normal[2]) > math.sin(math.radians(15)):
        raise ValueError("码面与竖直方向偏差超过 15°，请核对码面和外参")
    normal[2] = 0
    return tag, unit(normal)


@dataclass
class Waypoint:
    """保存一个路径点的名称、夹持中心、EE 毫米坐标和 pitch 度数。"""
    name: str
    tcp_mm: np.ndarray
    ee_mm: np.ndarray
    pitch_deg: float


def make_waypoints(tag, normal, cfg):
    """由观测和抓取配置生成接近、夹取和退出路径点，考虑工具偏置。"""
    depth, toward, height, tool, approach, withdraw, lift = vector(
        [cfg[k] for k in ("block_depth_mm", "toward_tag_mm", "height_offset_mm",
                          "tcp_forward_mm", "approach_mm", "withdraw_mm", "lift_mm")], 7)
    if depth <= 0 or abs(toward) >= depth / 2 or min(approach, withdraw, lift) <= 0:
        raise ValueError("检查方块深度、夹点到中心的偏移和接近/退出/抬升距离")
    center = tag - normal * depth / 2
    grip = center + normal * toward + UP * height + vector(cfg["trim_base_mm"], 3)
    radial = unit([*grip[:2], 0.])
    if radial @ (-normal) < math.cos(math.radians(15)):
        raise ValueError("请将贴码面朝向机械臂，四轴 PX100 的夹爪开合方向由腰轴决定")
    pts = [grip - radial * approach, grip, grip - radial * withdraw + UP * lift]
    goals = []
    for name, pos, pitch in zip(("接近点", "夹取点", "退出抬升点"), pts, vector(cfg["pitch_deg"], 3)):
        a = math.radians(pitch)
        if abs(pitch) >= 90 or pos[0] <= 0 or pos @ radial <= 0:
            raise ValueError(f"{name} 超出正面侧抓配置")
        tool_axis = radial * math.cos(a) - UP * math.sin(a)
        goals.append(Waypoint(name, pos, pos - tool * tool_axis, float(pitch)))
    return center, goals


# Dimensions from the installed stock px100 URDF, in mm. Pitch is positive nose down.
SHOULDER_Z, UPPER, FOREARM, TOOL = 93.1, math.hypot(35, 100), 100., 113.575
ALPHA = math.atan2(100, 35)


def forward(q):
    """四个关节角（rad）的 PX100 正运动学，返回 EE 基座坐标（mm）。"""
    waist, shoulder, elbow, wrist = vector(q, 4)
    angles = np.array([ALPHA - shoulder, -shoulder - elbow, -shoulder - elbow - wrist])
    lengths = np.array([UPPER, FOREARM, TOOL])
    radial = lengths @ np.cos(angles)
    return np.array([radial * math.cos(waist), radial * math.sin(waist),
                     SHOULDER_Z + lengths @ np.sin(angles)])


def forward_segment(start, end):
    # Check pivot centers along joint interpolation; no obstacle geometry here.
    """采样检查两组关节角之间是否保持代码规定的前伸条件。"""
    count = max(2, math.ceil(np.max(np.abs(end - start)) / math.radians(2)) + 1)
    waist, shoulder, elbow, wrist = np.linspace(start, end, count).T
    r_elbow = UPPER * np.cos(ALPHA - shoulder)
    r_wrist = r_elbow + FOREARM * np.cos(shoulder + elbow)
    r_hand = r_wrist + TOOL * np.cos(shoulder + elbow + wrist)
    return (np.all(abs(waist) <= math.pi / 2) and
            min(r_elbow.min(), r_wrist.min(), r_hand.min()) >= 0)


def inverse(goal, seed, limits=LIMITS):
    """为一个 Waypoint 求限位内的四关节角（rad），无合格前伸解时抛 ValueError。"""
    x, y, z = goal.ee_mm
    pitch = math.radians(goal.pitch_deg)
    reach = math.hypot(x, y) - TOOL * math.cos(pitch)
    height = z - SHOULDER_Z + TOOL * math.sin(pitch)
    cosine = (reach**2 + height**2 - UPPER**2 - FOREARM**2) / (2 * UPPER * FOREARM)
    solutions = []
    if x > 0 and abs(cosine) <= 1 + 1e-10:
        bend = math.acos(np.clip(cosine, -1, 1))
        for delta in (bend, -bend):
            arm_angle = math.atan2(height, reach) - math.atan2(
                FOREARM * math.sin(delta), UPPER + FOREARM * math.cos(delta))
            shoulder, elbow = ALPHA - arm_angle, -delta - ALPHA
            q = np.array([math.atan2(y, x), shoulder, elbow, pitch - shoulder - elbow])
            if (np.all((q >= limits[:, 0]) & (q <= limits[:, 1])) and forward_segment(seed, q)
                    and np.linalg.norm(forward(q) - goal.ee_mm) < .01):
                solutions.append(q)
    if not solutions:
        raise ValueError(f"{goal.name}没有满足前伸和限位的解：EE {goal.ee_mm.round(1)} mm，俯仰 {goal.pitch_deg}°")
    return min(solutions, key=lambda q: np.linalg.norm(q - seed))


def joint_plan(goals, home_deg, seed, limits=LIMITS, return_home=True):
    """组织关节路径并检查示教点、限位和前伸条件。"""
    home = np.radians(vector(home_deg, 4))
    if np.any((home < limits[:, 0]) | (home > limits[:, 1])):
        raise ValueError("Home 超出关节限位，请检查 home_joints_deg")
    path = []
    for goal in goals:
        seed = inverse(goal, seed, limits)
        path.append(seed)
    if return_home:
        if not forward_segment(seed, home):
            raise ValueError("回 Home 的关节插值经过后方，请调整 home_joints_deg")
        path.append(home)
    return path
