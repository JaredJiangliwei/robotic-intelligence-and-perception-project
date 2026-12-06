import rclpy, cv2
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

DICTS = ['DICT_5X5_50', 'DICT_5X5_100', 'DICT_5X5_250', 'DICT_5X5_1000',
         'DICT_4X4_50', 'DICT_6X6_250', 'DICT_ARUCO_ORIGINAL']

rclpy.init()
node = Node('aruco_probe')
bridge = CvBridge()
done = []

def cb(msg):
    img = bridge.imgmsg_to_cv2(msg, 'bgr8')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for name in DICTS:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
        det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
        corners, ids, _ = det.detectMarkers(gray)
        if ids is not None:
            print(f'{name}: ids={ids.flatten().tolist()}')
            cv2.aruco.drawDetectedMarkers(img, corners, ids)
    cv2.imwrite('aruco_probe.png', img)
    done.append(1)

node.create_subscription(Image, '/camera/camera/color/image_raw', cb, 10)
while not done:
    rclpy.spin_once(node)
print('saved aruco_probe.png')
