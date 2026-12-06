"""使用 camera_xyz 的深度观测和用户给出的外参，连续输出同一码中心的基座坐标。"""
import numpy as np
import camera_xyz

R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
# 单位米。保留所贴 transformation 的高度补偿。
T_M = np.array([-46.5, 71, 297.3])


def camera_to_base_mm(p_camera_mm):
    return R @ np.asarray(p_camera_mm, dtype=float).reshape(3) + T_M


def format_xyz(frame, xyz):
    if frame != "camera_color_optical_frame":
        raise ValueError(f"外参对应 camera_color_optical_frame，实际收到 {frame}")
    x, y, z = camera_to_base_mm(xyz)
    return f"px100/base_link  X={x:8.1f}  Y={y:8.1f}  Z={z:8.1f}  mm"


if __name__ == "__main__":
    camera_xyz.main(format_xyz=format_xyz)
