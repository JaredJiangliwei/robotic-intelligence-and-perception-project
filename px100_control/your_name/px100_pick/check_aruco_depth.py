"""locate_marker 的离线回归测试，使用合成图像与深度，执行不连接机械臂。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Offline checks for locate_marker. Run with: python work/check_aruco_depth.py
"""

import unittest

import cv2
import numpy as np

from aruco_depth import locate_marker


FAMILY = "DICT_4X4_50"
TAG = 7
LEFT, TOP, SIDE = 178, 36, 88
FX, FY, CX, CY = 400.0, 440.0, 158.0, 118.0


def scene():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "generateImageMarker"):
        tile = cv2.aruco.generateImageMarker(dictionary, TAG, SIDE)
    else:
        tile = cv2.aruco.drawMarker(dictionary, TAG, SIDE)
    gray = np.full((240, 320), 255, dtype=np.uint8)
    gray[TOP:TOP + SIDE, LEFT:LEFT + SIDE] = tile
    depth = np.full(gray.shape, 2100, dtype=np.uint16)
    depth[TOP:TOP + SIDE, LEFT:LEFT + SIDE] = 750
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), depth


class MarkerDepthChecks(unittest.TestCase):
    def setUp(self):
        self.color, self.depth = scene()

    def locate(self, **changes):
        args = dict(color=self.color, depth=self.depth, dictionary_name=FAMILY,
                    marker_id=TAG, fx=FX, fy=FY, cx=CX, cy=CY, depth_scale=0.001)
        args.update(changes)
        return locate_marker(**args)

    def check_position(self, result):
        u = LEFT + (SIDE - 1) / 2.0
        v = TOP + (SIDE - 1) / 2.0
        expected = [(u - CX) * 0.75 / FX, (v - CY) * 0.75 / FY, 0.75]
        np.testing.assert_allclose(result["position_m"], expected, rtol=0, atol=0.002)

    def test_offset_pixel_and_millimetres(self):
        self.check_position(self.locate())

    def test_float_depth_in_metres_with_holes(self):
        depth = self.depth.astype(np.float32) * 0.001
        depth[::4, ::4] = np.nan
        u, v = LEFT + SIDE // 2, TOP + SIDE // 2
        depth[v - 2:v + 3, u - 2:u + 3] = 0
        self.check_position(self.locate(depth=depth, depth_scale=1.0))

    def test_absent_marker(self):
        with self.assertRaises(ValueError):
            self.locate(marker_id=TAG + 1)

    def test_duplicate_marker(self):
        copy_top, copy_left = 140, 24
        self.color[copy_top:copy_top + SIDE, copy_left:copy_left + SIDE] = (
            self.color[TOP:TOP + SIDE, LEFT:LEFT + SIDE])
        with self.assertRaises(ValueError):
            self.locate()

    def test_misaligned_shape(self):
        with self.assertRaises(ValueError):
            self.locate(depth=self.depth[::2, ::2])

    def test_no_valid_depth_on_marker(self):
        for invalid in (0, -1, np.nan, np.inf):
            with self.subTest(invalid=invalid):
                depth = self.depth.astype(np.float32)
                depth[TOP:TOP + SIDE, LEFT:LEFT + SIDE] = invalid
                with self.assertRaises(ValueError):
                    self.locate(depth=depth)

    def test_invalid_intrinsics_or_scale(self):
        for invalid in (dict(fx=0), dict(fy=-1), dict(cx=np.nan),
                        dict(cy=np.inf), dict(depth_scale=0)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    self.locate(**invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
