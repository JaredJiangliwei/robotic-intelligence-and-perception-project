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
        p_camera = np.asarray(p_camera).reshape(3)
        p_base = (R @ p_camera + t).reshape(3)
        return p_base

def main():
    rclpy.init()
    rclpy.spin(ArucoPose())

if __name__ == '__main__':
    main()