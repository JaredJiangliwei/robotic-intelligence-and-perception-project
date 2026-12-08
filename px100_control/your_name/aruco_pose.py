"""单目 PnP 检测 0 号码的旋转向量和平移向量，依赖写死的码边长和相机内参。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。
"""
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

TOPIC = '/camera/camera/color/image_raw'
MARKER_ID = 0
L = 0.0345  # 黑框外边长，米（需实测确认）

# ✅ 640x480 的真实内参（来自 /camera/camera/color/camera_info）
K = np.array([[603.8506469726562, 0.0, 322.16412353515625],
              [0.0, 602.669189453125, 252.5768585205078],
              [0.0, 0.0, 1.0]], dtype=np.float64)
DIST = np.zeros(5)  # d 全 0，硬件已去畸变

OBJ = np.array([[-L/2,  L/2, 0],
                [ L/2,  L/2, 0],
                [ L/2, -L/2, 0],
                [-L/2, -L/2, 0]], dtype=np.float64)

class ArucoPose(Node):
    def __init__(self):
        super().__init__('aruco_pose')
        self.bridge = CvBridge()

        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.minMarkerPerimeterRate = 0.02
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23

        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        # ✅ 把调好的 params 传进去，不再新建默认参数
        self.det = cv2.aruco.ArucoDetector(d, params)

        self.create_subscription(Image, TOPIC, self.callback, 10)

    def callback(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None:
            return
        for c, i in zip(corners, ids.flatten()):
            if i != MARKER_ID:
                continue
            # ✅ 换用 ITERATIVE，避免 IPPE 在正面观测下的多解跳变
            ok, rvec, tvec = cv2.solvePnP(
                OBJ, c.reshape(4, 2), K, DIST, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue

            # ✅ 重投影误差：判断这一帧解是否可信（正常 < 2 px）
            proj, _ = cv2.projectPoints(OBJ, rvec, tvec, K, DIST)
            err = np.linalg.norm(
                proj.reshape(4, 2) - c.reshape(4, 2), axis=1).mean()

            x, y, z = tvec.flatten()
            self.get_logger().info(
                f'x={x:.3f} y={y:.3f} z={z:.3f} m  reproj={err:.2f}px',
                throttle_duration_sec=0.2)

def main():
    rclpy.init()
    rclpy.spin(ArucoPose())

if __name__ == '__main__':
    main()