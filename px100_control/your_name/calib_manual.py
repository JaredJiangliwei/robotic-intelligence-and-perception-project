"""早期交互式末端对点采集，记录 cam/base/T 并保存 calib_pairs.json。导入即创建控制对象和执行交互，包含力矩切换。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。
"""
import json
import numpy as np
import cv2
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
bridge = CvBridge()
det = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    cv2.aruco.DetectorParameters())
buf = []  # 最近的标记测量（相机坐标系）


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
                buf.append(tvec.flatten())
                del buf[:-30]


bot.core.create_subscription(Image, TOPIC, cb, 10)

pairs = []
try:
    bot.core.robot_torque_enable('group', 'arm', False)
    print('arm 力矩已关闭，请先用手托住机械臂再继续。')
    print('把夹爪指尖对准标记中心，按回车采集；输入 q 回车结束。')
    while True:
        s = input('> ')
        if s.strip().lower() == 'q':
            break
        if len(buf) < 10:
            print('相机最近没看到标记，请确认标记可见后重试')
            continue
        p_cam = np.median(np.array(buf), axis=0)
        T = bot.arm.get_ee_pose()
        p_base = T[:3, 3]
        pairs.append({'cam': p_cam.tolist(), 'base': p_base.tolist(),
                      'T': T.tolist()})
        print(f'#{len(pairs)} marker(cam)={p_cam.round(3)}  ee(base)={p_base.round(3)}')
        buf.clear()  # 清空，下一次必须是新的测量
finally:
    bot.core.robot_torque_enable('group', 'arm', True)
    json.dump(pairs, open('calib_pairs.json', 'w'), indent=2)
    print(f'已保存 {len(pairs)} 组到 calib_pairs.json')
    bot.shutdown()