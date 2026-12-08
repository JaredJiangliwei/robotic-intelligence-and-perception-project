#!/usr/bin/env python3
"""发布码表面中心的相机与机械臂基座坐标，基座转换使用标定文件或 TF，单位 m。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Publish the observed ArUco surface center, in optical-frame and arm-base meters.
"""

import json
import math
import time
from pathlib import Path

import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from aruco_depth import locate_marker


def checked_rotation(values):
    matrix = np.asarray(values, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), rtol=0, atol=1e-5)
            or not np.isclose(np.linalg.det(matrix), 1.0, rtol=0, atol=1e-5)):
        raise ValueError("Expected an orthonormal 3x3 rotation with determinant +1")
    return Rotation.from_matrix(matrix)


def load_calibration(filename, base_frame):
    with Path(filename).expanduser().open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("parent_frame") != base_frame:
        raise ValueError("Calibration parent_frame must equal base_frame")
    child = data.get("child_frame")
    if not isinstance(child, str) or not child or child.startswith("/") or child == base_frame:
        raise ValueError("Calibration child_frame must name the camera optical frame")
    translation = np.asarray(data.get("translation"), dtype=np.float64)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("Expected calibration translation [x,y,z] in meters")
    return child, checked_rotation(data.get("rotation")), translation


def color_intrinsics(color, depth, info):
    frame = color.header.frame_id
    if not frame or frame != depth.header.frame_id or frame != info.header.frame_id:
        raise ValueError("Color, aligned depth and CameraInfo must share the color optical frame")
    shape = (color.width, color.height)
    if shape != (depth.width, depth.height) or shape != (info.width, info.height):
        raise ValueError("Color, aligned depth and CameraInfo resolutions differ")
    if max(info.binning_x, info.binning_y) > 1 or info.roi.x_offset or info.roi.y_offset:
        raise ValueError("Cropped or binned camera calibration is unsupported")
    if info.roi.width not in (0, color.width) or info.roi.height not in (0, color.height):
        raise ValueError("CameraInfo ROI must describe the full image")
    # The default topic is color/image_raw. Its K applies directly only for a pinhole
    # stream with zero distortion. Fisheye with zero coefficients is still not pinhole.
    if info.distortion_model not in ("plumb_bob", "rational_polynomial"):
        raise ValueError(f"Unsupported optical model: {info.distortion_model!r}")
    if len(info.d) == 0 or not np.allclose(info.d, 0.0, atol=1e-10, rtol=0):
        raise ValueError("Expected zero distortion for the registered color/depth pair")
    k = info.k
    if (not np.isfinite(k).all() or k[0] <= 0 or k[4] <= 0
            or not np.allclose([k[1], k[3], k[6], k[7], k[8]], [0, 0, 0, 0, 1])):
        raise ValueError("CameraInfo has invalid pinhole intrinsics")
    return k[0], k[4], k[2], k[5]


class BlockTarget(Node):
    def __init__(self):
        super().__init__("block_target")
        def param(name, default):
            return self.declare_parameter(name, default).value

        self.dictionary = param("dictionary", "DICT_4X4_50")
        self.marker_id = param("marker_id", 0)
        self.base_frame = param("base_frame", "px100/base_link")
        self.max_age = param("max_age_s", 0.5)
        self.uint16_scale = param("depth_unit_m", 0.001)
        slop = param("sync_slop_s", 0.04)
        if not all(math.isfinite(v) and v > 0 for v in (self.max_age, self.uint16_scale, slop)):
            raise ValueError("max_age_s, depth_unit_m and sync_slop_s must be finite and positive")
        if not self.base_frame or self.base_frame.startswith("/"):
            raise ValueError("base_frame must be a TF frame ID without a leading slash")
        self.bridge = CvBridge()
        calibration_file = param("calibration_file", "")
        self.calibration = None
        if calibration_file:
            self.calibration = load_calibration(calibration_file, self.base_frame)
        else:
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
        self.camera_pub = self.create_publisher(PointStamped, "/block_target/camera", 1)
        self.base_pub = self.create_publisher(PointStamped, "/block_target/base", 1)
        self.pose_pub = self.create_publisher(PoseStamped, "/block_target/marker_pose_base", 1)
        self.last_pair_time = time.monotonic()

        inputs = [
            (Image, param("color_topic", "/camera/camera/color/image_raw")),
            (Image, param("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw")),
            (CameraInfo, param("info_topic", "/camera/camera/color/camera_info")),
        ]
        self.inputs = [
            message_filters.Subscriber(self, msg_type, topic, qos_profile=qos_profile_sensor_data)
            for msg_type, topic in inputs
        ]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.inputs, 6, slop)
        self.sync.registerCallback(self.on_images)
        self.create_timer(5.0, self.check_inputs)
        self.get_logger().info(
            f"Looking for {self.dictionary} ID {self.marker_id}. Inputs: " +
            ", ".join(topic for _, topic in inputs) +
            f". Publishing marker surface center in camera and {self.base_frame} frames. "
            f"Extrinsics: {calibration_file or 'TF at image time'}."
        )

    def check_inputs(self):
        if time.monotonic() - self.last_pair_time > 5.0:
            self.get_logger().warning(
                "Waiting for synchronized color, aligned depth, and CameraInfo. "
                "Check camera topics, depth alignment, and timestamp differences."
            )

    def check_stamps(self, stamps):
        now = self.get_clock().now().nanoseconds
        for stamp in stamps:
            age_s = (now - stamp) / 1e9
            if stamp <= 0 or age_s > self.max_age or age_s < -0.05:
                raise ValueError(f"Invalid or stale observation (age {age_s:.3f} s)")

    def base_from_camera(self, header):
        if self.calibration is not None:
            child, rotation, translation = self.calibration
            if child != header.frame_id:
                raise ValueError(f"Calibration uses {child}, but image uses {header.frame_id}")
            return rotation, translation
        transform = self.tf.lookup_transform(
            self.base_frame, header.frame_id, Time.from_msg(header.stamp)
        ).transform
        q, t = transform.rotation, transform.translation
        quaternion = [q.x, q.y, q.z, q.w]
        translation = [t.x, t.y, t.z]
        if (not np.isfinite(translation).all()
                or not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-3)):
            raise ValueError("TF contains an invalid translation or quaternion")
        return Rotation.from_quat(quaternion), translation

    def on_images(self, color, depth, info):
        self.last_pair_time = time.monotonic()
        try:
            stamps = [Time.from_msg(msg.header.stamp).nanoseconds for msg in (color, depth, info)]
            self.check_stamps(stamps)
            intrinsics = color_intrinsics(color, depth, info)
            if depth.encoding.upper() == "16UC1":
                scale = self.uint16_scale
            elif depth.encoding.upper() == "32FC1":
                scale = 1.0
            else:
                raise ValueError(f"Expected 16UC1 or 32FC1 aligned depth, got {depth.encoding!r}")
            pixels = self.bridge.imgmsg_to_cv2(color, desired_encoding="bgr8")
            distances = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
            result = locate_marker(
                pixels, distances, self.dictionary, self.marker_id, *intrinsics, scale
            )
            self.check_stamps(stamps)
        except (TypeError, ValueError, CvBridgeError) as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)
            return

        camera_point = PointStamped()
        camera_point.header = color.header
        camera_point.point.x, camera_point.point.y, camera_point.point.z = result["position_m"]
        self.camera_pub.publish(camera_point)
        try:
            rotation, translation = self.base_from_camera(color.header)
        except (ValueError, TransformException) as error:
            self.get_logger().warning(
                f"Camera point available; no valid transform to {self.base_frame}: {error}",
                throttle_duration_sec=3.0,
            )
            return
        base_xyz = rotation.apply(result["position_m"]) + translation
        base_point = PointStamped()
        base_point.header.frame_id = self.base_frame
        base_point.header.stamp = color.header.stamp
        base_point.point.x, base_point.point.y, base_point.point.z = base_xyz.tolist()
        self.base_pub.publish(base_point)
        marker_matrix = result.get("rotation_camera_from_marker")
        if marker_matrix is None:
            self.get_logger().warning(
                "Valid marker center; waiting for a reliable marker orientation.",
                throttle_duration_sec=3.0,
            )
            return
        try:
            base_marker = rotation * checked_rotation(marker_matrix)
        except (TypeError, ValueError) as error:
            self.get_logger().warning(str(error), throttle_duration_sec=3.0)
            return
        marker_pose = PoseStamped()
        marker_pose.header = base_point.header
        marker_pose.pose.position = base_point.point
        q = marker_pose.pose.orientation
        q.x, q.y, q.z, q.w = base_marker.as_quat().tolist()
        self.pose_pub.publish(marker_pose)


def main():
    rclpy.init()
    node = None
    try:
        node = BlockTarget()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
