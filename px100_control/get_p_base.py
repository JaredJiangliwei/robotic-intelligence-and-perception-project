"""早期单目 ArUco PnP 和相机到基座坐标转换示例。

使用写死的码尺寸 L、内参 K、零畸变和旧 R/t，输出坐标为 m，不依赖深度图。
分辨率或相机安装改变时需重新校对这些参数。当前 RGB-D 抓取以 simple_pick.py 为准。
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

K = np.array([[603.8506469726562, 0.0, 322.16412353515625],
              [0.0, 602.669189453125, 252.5768585205078],
              [0.0, 0.0, 1.0]], dtype=np.float64)
DIST = np.zeros(5)  # d 全 0，硬件已去畸变

OBJ = np.array([[-L/2,  L/2, 0],
                [ L/2,  L/2, 0],
                [ L/2, -L/2, 0],
                [-L/2, -L/2, 0]], dtype=np.float64)

R = np.array([[0, 0, 1],
              [-1, 0, 0],
              [0, -1, 0]
])  # 相机坐标系到机械臂坐标系的旋转矩阵

t = np.array([-0.031484098747, 0.036369904321, 0.265804081733+0.07])  # 相机坐标系到机械臂坐标系的平移向量，单位 m

class ArucoPose(Node):
    """彩色图单目 PnP 与旧外参转换的 ROS 节点。"""
    def __init__(self):
        """使用写死的 K、L 配置检测器，并订阅彩色图。"""
        super().__init__('aruco_pose')
        self.bridge = CvBridge()

        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.minMarkerPerimeterRate = 0.02
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23

        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.det = cv2.aruco.ArucoDetector(d, params)

        self.create_subscription(Image, TOPIC, self.callback, 10)

    def callback(self, msg):
        """检测目标码，PnP 求相机点，转换并打印基座点及重投影误差。"""
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None:
            return
        for c, i in zip(corners, ids.flatten()):
            if i != MARKER_ID:
                continue
            ok, rvec, tvec = cv2.solvePnP(
                OBJ, c.reshape(4, 2), K, DIST, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue

            proj, _ = cv2.projectPoints(OBJ, rvec, tvec, K, DIST)
            err = np.linalg.norm(
                proj.reshape(4, 2) - c.reshape(4, 2), axis=1).mean()

            x, y, z = tvec.flatten()
            
            p_base = self.camera_to_base(tvec).flatten()
            self.get_logger().info(
                f'cam=({x:.3f},{y:.3f},{z:.3f}) base=({p_base[0]:.3f},{p_base[1]:.3f},{p_base[2]:.3f}) reproj={err:.2f}px',
                throttle_duration_sec=0.2)

    def camera_to_base(self, p_camera):
        """将形状为 3 或 3x1 的相机坐标（m）转换为基座三维坐标（m）。"""
        p_camera = np.asarray(p_camera).reshape(3)
        p_base = (R @ p_camera + t).reshape(3)
        return p_base

def main():
    """初始化并运行单目观测节点。"""
    rclpy.init()
    rclpy.spin(ArucoPose())

if __name__ == '__main__':
    main()