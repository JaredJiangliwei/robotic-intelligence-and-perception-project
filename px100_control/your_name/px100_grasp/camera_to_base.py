"""观察 ArUco 码中心后使用本文件写死的 R/T 转换并打印基座毫米坐标。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Print the detected marker center in px100/base_link, in millimetres.
"""
import json
from pathlib import Path
import sys

import numpy as np
from coordinates import vector

HERE = Path(__file__).resolve().parent
BASE = "px100/base_link"


def transform(point_m, camera_frame, extrinsics):
    if (extrinsics["parent_frame"] != BASE or extrinsics["child_frame"] != camera_frame
            or extrinsics.get("units", "m") != "m"):
        raise ValueError("请核对外参的父帧、相机光学帧和长度单位（米）")
    r = np.asarray(extrinsics["rotation"], dtype=float)
    if (r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-5)):
        raise ValueError("外参旋转矩阵无效")
    return 1000 * (r @ vector(point_m, 3) + vector(extrinsics["translation"], 3))


def main():
    from vision import camera
    config = json.loads((HERE / "settings.json").read_text(encoding="utf-8-sig"))
    path = HERE / Path(config["calibration_file"]).expanduser()
    if not path.is_file():
        path = HERE / "preview_extrinsics.json"
    ext = json.loads(path.read_text(encoding="utf-8-sig"))
    with camera(config["vision"]) as reader:
        obs = reader.capture(need_normal=False)
    x, y, z = transform(obs["position_m"], obs["frame"], ext)
    label = "（初步标定估计）" if ext.get("preview_only") else ""
    print(f"{BASE} 码中心{label}：X={x:.1f} mm  Y={y:.1f} mm  Z={z:.1f} mm")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        sys.exit(str(error))
