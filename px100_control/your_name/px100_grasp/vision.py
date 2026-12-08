"""接收同步 RGB-D 观测并等待静止码，封装 Reader 和 camera 上下文管理器。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Observe a stationary ArUco in aligned RealSense RGB-D frames. No motor interface.
"""
from collections import deque
from contextlib import contextmanager
import math
import time
import numpy as np
from aruco_depth import locate_marker
from coordinates import unit


def stamp_ns(header):
    """将 ROS 时间戳转换成纳秒整数。"""
    return header.stamp.sec * 10**9 + header.stamp.nanosec


def observe_images(color, depth, info, bridge, cfg):
    """由同步 RGB-D 和内参计算一次码位置，按需附带表面法线。"""
    frame = cfg["camera_frame"]
    if any(m.header.frame_id != frame for m in (color, depth, info)):
        raise ValueError("彩色、配准深度及 CameraInfo 的光学帧应与配置相同")
    if any((m.width, m.height) != (color.width, color.height) for m in (depth, info)):
        raise ValueError("三路图像的宽高不匹配")
    if (info.distortion_model not in ("plumb_bob", "rational_polynomial")
            or not len(info.d) or not np.allclose(info.d, 0., rtol=0, atol=1e-10)
            or max(info.binning_x, info.binning_y) > 1
            or info.roi.x_offset or info.roi.y_offset
            or info.roi.width not in (0, color.width) or info.roi.height not in (0, color.height)):
        raise ValueError("此配置需要零畸变、全分辨率的彩色图和对齐到它的深度图")
    scale = {"16UC1": cfg["depth_unit_m"], "32FC1": 1.0}.get(depth.encoding.upper())
    if scale is None:
        raise ValueError(f"不支持的深度编码 {depth.encoding}")
    k = np.asarray(info.k)
    if not np.isfinite(k).all() or not np.allclose(k[[1,3,6,7,8]], [0,0,0,0,1]):
        raise ValueError("CameraInfo 内参无效")
    result = locate_marker(bridge.imgmsg_to_cv2(color, "bgr8"),
                           bridge.imgmsg_to_cv2(depth, "passthrough"),
                           cfg["dictionary"], cfg["marker_id"], k[0], k[4], k[2], k[5], scale)
    rotation = result.get("rotation_camera_from_marker")
    return dict(frame=frame, position_m=result["position_m"],
                normal_camera=None if rotation is None else np.asarray(rotation)[:, 2].tolist())


def agrees(a, b):
    """检查当前与参考观测的位置、法线是否在允许差异内。"""
    if np.linalg.norm(np.subtract(a["position_m"], b["position_m"])) > .003:
        return False
    normals = a["normal_camera"], b["normal_camera"]
    return any(n is None for n in normals) or np.dot(*normals) >= math.cos(math.radians(6))


class Reader:
    """维护同步订阅和稳定样本缓存的相机观测对象。"""
    def __init__(self, node, cfg):
        from cv_bridge import CvBridge
        import message_filters
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        self.node, self.cfg, self.bridge = node, cfg, CvBridge()
        self.samples = deque(maxlen=cfg["stable_frames"])
        self.subs = [message_filters.Subscriber(node, typ, cfg[key], qos_profile=qos_profile_sensor_data)
                     for key, typ in (("color_topic", Image), ("depth_topic", Image), ("info_topic", CameraInfo))]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subs, 8, 0.04)
        self.sync.registerCallback(self.receive)
        self.start = self.last = 0
        self.need_normal = False
        self.reason = ""

    def receive(self, color, depth, info):
        from cv_bridge import CvBridgeError
        stamps = [stamp_ns(m.header) for m in (color, depth, info)]
        now = self.node.get_clock().now().nanoseconds
        if min(stamps) < self.start or stamps[0] <= self.last or max(stamps) > now + 20_000_000:
            return
        if now - min(stamps) > 350_000_000:
            self.samples.clear()
            self.reason = "图像时间戳已过期"
            return
        if stamps[0] - self.last > 350_000_000:
            self.samples.clear()
        self.last = stamps[0]
        try:
            obs = observe_images(color, depth, info, self.bridge, self.cfg)
            if self.need_normal and obs["normal_camera"] is None:
                raise ValueError("已找到码中心，等待可靠的码面法向")
        except (CvBridgeError, ValueError) as exc:
            self.samples.clear()
            self.reason = str(exc)
            return
        if not all(agrees(obs, old) for old in self.samples):
            self.samples.clear()
            self.reason = "标记位置或朝向不稳定"
        self.samples.append(obs)

    def capture(self, need_normal=True, anchor=None):
        self.need_normal = need_normal
        self.samples.clear()
        self.start = self.node.get_clock().now().nanoseconds
        self.reason = "还没有同步的彩色、配准深度及 CameraInfo"
        end = time.monotonic() + self.cfg["timeout_s"]
        while len(self.samples) < self.samples.maxlen:
            if time.monotonic() >= end:
                raise RuntimeError("识别超时：" + self.reason)
            self.executor.spin_once(timeout_sec=.1)
        if anchor is not None and not all(agrees(anchor, row) for row in self.samples):
            raise ValueError("目标已移动，请重新预览")
        normals = [row["normal_camera"] for row in self.samples if row["normal_camera"] is not None]
        return dict(frame=self.cfg["camera_frame"],
                    position_m=np.median([row["position_m"] for row in self.samples], axis=0).tolist(),
                    normal_camera=unit(np.mean(normals, axis=0)).tolist() if normals else None)


@contextmanager
def camera(cfg):
    """创建独立 ROS context 与 Reader，yield 给调用方，退出时清理执行器和节点。"""
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    ctx = Context()
    rclpy.init(args=[], context=ctx)
    node = Node("px100_grasp_vision", context=ctx)
    executor = SingleThreadedExecutor(context=ctx)
    executor.add_node(node)
    try:
        reader = Reader(node, cfg)
        reader.executor = executor
        yield reader
    finally:
        executor.shutdown()
        node.destroy_node()
        ctx.try_shutdown()
