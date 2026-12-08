"""调用 camera_xyz 的观测，将相机坐标通过本文件 R/T_MM 转换为基座毫米坐标。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
使用 camera_xyz 的深度观测和用户给出的外参，连续输出同一码中心的基座坐标。
"""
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
