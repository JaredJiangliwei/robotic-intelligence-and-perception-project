#!/usr/bin/env python3
"""早期只读关节位置打印器，订阅 /px100/joint_states。

回调按名称打印 position，日志节流约 0.5 秒。旋转关节为 rad，夹指位置为 m。
需要已有驱动和一致 ROS 域；要打印完整原始消息可使用 print_joint_states.py。
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

class JointStateReader(Node):
    """只读接收 JointState 的 ROS 节点，保留最近消息。"""
    def __init__(self):
        """创建 /px100/joint_states 订阅。"""
        super().__init__('joint_state_reader')
        self.sub = self.create_subscription(
            JointState,
            '/px100/joint_states',
            self.callback,
            10
        )
        self.latest = None

    def callback(self, msg):
        """按 name/position 成对输出，日志节流 0.5 秒。"""
        self.latest = msg
        # 将关节名和位置一一对应打印
        pairs = list(zip(msg.name, msg.position))
        info = '  '.join([f'{n}={p:.4f}' for n, p in pairs])
        self.get_logger().info(info, throttle_duration_sec=0.5)

def main():
    """初始化 ROS，保持节点运行，Ctrl+C 后清理。"""
    rclpy.init()
    node = JointStateReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()