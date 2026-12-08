#!/usr/bin/env python3
"""独立接收彩色、对齐深度和相机参数，持续打印 0 号码中心在光学坐标系中的位置。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
连续输出 0 号 ArUco 黑框中心在彩色相机光学坐标系中的位置。Ctrl+C 退出。
"""
import os
import time

import cv2
import numpy as np

MARKER_ID = 0
CAMERA = "/camera/camera"
DEPTH_UNIT_MM = 1.0  # RealSense ROS 16UC1 深度，毫米/单位


def measure(corners, depth_mm, k):
    """用码面中心区域的有效深度和中心像素反投影，输出毫米。"""
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    h = cv2.getPerspectiveTransform(square, np.float32(corners).reshape(4, 2))
    targets = np.float32([[[.5, .5], [.35, .35], [.65, .35], [.65, .65], [.35, .65]]])
    pixels = cv2.perspectiveTransform(targets, h)[0]
    u, v = pixels[0]
    polygon = np.rint(pixels[1:]).astype(np.int32)
    x, y, w, height = cv2.boundingRect(polygon)
    if x < 0 or y < 0 or x+w > depth_mm.shape[1] or y+height > depth_mm.shape[0]:
        raise ValueError("码中心区域超出深度图边界")
    mask = np.zeros((height,w), np.uint8)
    cv2.fillConvexPoly(mask, polygon-[x,y], 1)
    samples = depth_mm[y:y+height,x:x+w][mask.astype(bool)]
    valid = samples[np.isfinite(samples) & (samples > 0)]
    if len(valid) < max(5,len(samples)/2):
        raise ValueError("看到了码，码面有效深度不足")
    z = float(np.median(valid))
    return (u-k[2])*z/k[0], (v-k[5])*z/k[4], z


def main(format_xyz=None):
    import message_filters
    import rclpy
    from cv_bridge import CvBridge, CvBridgeError
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from geometry_msgs.msg import PointStamped

    os.environ.setdefault("ROS_DOMAIN_ID","23")
    rclpy.init()
    node = rclpy.create_node("continuous_camera_xyz")
    pub = node.create_publisher(PointStamped, "aruco0/point", 10)
    bridge = CvBridge()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    last_sync = time.monotonic()
    last_print = 0.

    def report(message, interval):
        nonlocal last_print
        now = time.monotonic()
        if now-last_print >= interval:
            print(message,flush=True)
            last_print = now

    def receive(color, depth, info):
        nonlocal last_sync
        last_sync = time.monotonic()
        try:
            now = node.get_clock().now().nanoseconds
            for msg in (color,depth,info):
                age = now - (msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec)
                if not -50_000_000 <= age <= 500_000_000:
                    raise ValueError("相机帧时间过期")
                if (not color.header.frame_id or msg.header.frame_id != color.header.frame_id
                        or (msg.width,msg.height) != (color.width,color.height)):
                    raise ValueError("彩色、配准深度与相机内参的坐标系或分辨率不一致")
            if (not np.isfinite(info.k).all() or min(info.k[0],info.k[4]) <= 0
                    or info.distortion_model not in ("plumb_bob","rational_polynomial")
                    or not np.allclose(info.d,0,atol=1e-10)):
                raise ValueError("需要有效的零畸变彩色相机内参")
            gray = bridge.imgmsg_to_cv2(color,"mono8")
            corners, ids, _ = detector.detectMarkers(gray)
            matches = [] if ids is None else np.flatnonzero(ids.ravel()==MARKER_ID)
            if len(matches) != 1:
                raise ValueError("未看到 0 号码" if not len(matches) else "画面中有多个 0 号码")
            scale = {"16UC1":DEPTH_UNIT_MM, "32FC1":1000.}.get(depth.encoding.upper())
            if scale is None:
                raise ValueError("不支持的深度格式 "+depth.encoding)
            image = bridge.imgmsg_to_cv2(depth,"passthrough")
            xyz = measure(corners[matches[0]], image if scale==1 else image*scale, info.k)
            out = PointStamped()
            out.header = color.header              # 关键：沿用彩色图的时间戳和 frame_id
            out.point.x = xyz[0] / 1000.0          # 毫米 -> 米，ROS 标准单位
            out.point.y = xyz[1] / 1000.0
            out.point.z = xyz[2] / 1000.0
            pub.publish(out)
            if format_xyz is None:
                line = f"{color.header.frame_id}  X={xyz[0]:8.1f}  Y={xyz[1]:8.1f}  Z={xyz[2]:8.1f}  mm"

            else:
                line = format_xyz(color.header.frame_id, xyz)
            report(line, .2)
        except (ValueError, CvBridgeError, cv2.error) as exc:
            report(str(exc),1.)

    def check_stream():
        if time.monotonic()-last_sync > 3:
            report("等候同步的彩色图、配准深度图和相机内参……",2.)

    topics = ((Image,"color/image_raw"),(Image,"aligned_depth_to_color/image_raw"),(CameraInfo,"color/camera_info"))
    subs = [message_filters.Subscriber(node, typ, CAMERA+"/"+topic, qos_profile=qos_profile_sensor_data)
            for typ,topic in topics]
    sync = message_filters.ApproximateTimeSynchronizer(subs,10,.04)
    sync.registerCallback(receive)
    node.create_timer(1.,check_stream)
    print("读取 0 号码中心，单位毫米。X 向右、Y 向下、Z 向前。Ctrl+C 退出。",flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
