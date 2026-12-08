#!/usr/bin/env python3
"""通过 TF 只读查询 px100/base_link 到 px100/ee_gripper_link 的末端位姿。

需要 robot_state_publisher 和相应 TF；查询周期 0.1 秒，输出日志节流为 0.5 秒。
位置输出为 m，roll/pitch/yaw 为 rad，与 monitor_px100.py 的 mm/度输出单位不同。
"""
import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
import math

def quat_to_euler(x, y, z, w):
    # 四元数转欧拉角 (roll, pitch, yaw)，单位弧度
    """将 ROS xyzw 四元数转为 roll/pitch/yaw，返回值单位 rad。"""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

class EEPoseReader(Node):
    """使用 TF Buffer 查询末端相对基座位姿的只读 ROS 节点。"""
    def __init__(self):
        """创建 TF 监听器与 0.1 秒查询定时器。"""
        super().__init__('ee_pose_reader')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # 定时查询，10Hz
        self.create_timer(0.1, self.timer_cb)

    def timer_cb(self):
        """查最新 TF，输出位置 m 与姿态 rad，TF 暂缺时节流提示。"""
        try:
            # 查询 base_link 到末端夹爪坐标系的变换
            trans = self.tf_buffer.lookup_transform(
                'px100/base_link',          # 目标坐标系（基座）
                'px100/ee_gripper_link',    # 源坐标系（末端）
                rclpy.time.Time())          # 最新可用时间
        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().warn(f'TF 查询失败: {e}', throttle_duration_sec=2.0)
            return

        t = trans.transform.translation
        q = trans.transform.rotation
        roll, pitch, yaw = quat_to_euler(q.x, q.y, q.z, q.w)

        self.get_logger().info(
            f'pos=({t.x:.4f},{t.y:.4f},{t.z:.4f})  '
            f'rpy=({roll:.4f},{pitch:.4f},{yaw:.4f})',
            throttle_duration_sec=0.5)

def main():
    """保持 TF 节点运行，Ctrl+C 后清理。"""
    rclpy.init()
    node = EEPoseReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()