#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

class JointStateReader(Node):
    def __init__(self):
        super().__init__('joint_state_reader')
        self.sub = self.create_subscription(
            JointState,
            '/px100/joint_states',
            self.callback,
            10
        )
        self.latest = None

    def callback(self, msg):
        self.latest = msg
        # 将关节名和位置一一对应打印
        pairs = list(zip(msg.name, msg.position))
        info = '  '.join([f'{n}={p:.4f}' for n, p in pairs])
        self.get_logger().info(info, throttle_duration_sec=0.5)

def main():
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