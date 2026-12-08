"""早期手动末端对点采集，卸力后记录相机 PnP 点与 EE 点到 calib_pairs.json。导入就会建立连接并进入采集流程。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。
"""
import json
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS

TOPIC = '/camera/camera/color/image_raw'
MARKER_ID = 0
L = 0.0345
K = np.array([[905.776, 0, 643.246], [0, 904.004, 378.865], [0, 0, 1]])
DIST = np.zeros(5)
OBJ = np.array([[-L/2, L/2, 0], [L/2, L/2, 0], [L/2, -L/2, 0], [-L/2, -L/2, 0]])

bot = InterbotixManipulatorXS("px100", "arm", "gripper")
node = bot.core.get_node()          # 复用机器人节点，免得再建一个
bridge = CvBridge()
det = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    cv2.aruco.DetectorParameters())
samples = []                         # 最近的相机测量

def cb(msg):
    gray = cv2.cvtColor(bridge.imgmsg_to_cv2(msg, 'bgr8'), cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return
    for c, i in zip(corners, ids.flatten()):
        if i == MARKER_ID:
            ok, rvec, tvec = cv2.solvePnP(OBJ, c.reshape(4, 2), K, DIST,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                samples.append(tvec.flatten())
                del samples[:-30]

node.create_subscription(Image, TOPIC, cb, 10)

pairs = []
try:
    # 关闭腰、肩、肘、腕的力矩，手可以掰动；夹爪不动
    bot.core.robot_torque_enable('group', 'arm', False)
    print('力矩已关闭，可以手动掰动机械臂。')
    while True:
        s = input('把夹爪指尖放到标记中心，按回车采集（输入 q 结束）：')
        if s.strip() == 'q':
            break
        if len(samples) < 20:
            print('相机最近没看到标记，请确认标记可见后重试')
            continue
        p_cam = np.median(np.array(samples), axis=0)
        T = bot.arm.get_ee_pose()
        p_base = T[:3, 3].copy()
        pairs.append({'cam': p_cam.tolist(), 'base': p_base.tolist()})
        print(f'#{len(pairs)} cam={p_cam.round(3)} base={p_base.round(3)}')
finally:
    bot.core.robot_torque_enable('group', 'arm', True)
    json.dump(pairs, open('calib_pairs.json', 'w'), indent=2)
    print(f'已保存 {len(pairs)} 组到 calib_pairs.json')
    bot.shutdown()
