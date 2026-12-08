#!/usr/bin/env python3
"""只读打印 /px100/joint_states 的 name、position、velocity、effort 和时间戳。

每 0.1 秒输出最近一次消息，消息中各数组按 name 对应，缺失的数组保持原样。
旋转关节位置为 rad，夹指位置为 m，effort 单位以驱动和电机实现为准。
不发布控制指令；ROS 域默认 23，Ctrl+C 退出，过期消息会显示提示。
"""
import os
import time

import rclpy
from sensor_msgs.msg import JointState


TOPIC = "/px100/joint_states"
PRINT_INTERVAL = 0.1


def main():
    """只订阅 JointState 并创建 0.1 秒定时打印，Ctrl+C 后清理节点。"""
    os.environ.setdefault("ROS_DOMAIN_ID", "23")
    rclpy.init(args=[])
    node = rclpy.create_node("print_joint_states")
    latest = []
    received_at = [0.0]

    def receive(msg):
        """保存最新消息和接收时间，以供定时打印。"""
        latest[:] = [msg]
        received_at[0] = time.monotonic()

    def show():
        """原样打印按 name 排列的数组，缺少新消息或反馈过期时输出提示。"""
        if not latest:
            print("等待关节数据：" + TOPIC, flush=True)
            return
        age = time.monotonic() - received_at[0]
        if age > 0.5:
            print("关节数据已中断，最近一条距今", round(age, 1), "秒", flush=True)
            return
        msg = latest[0]
        print("时间戳：", msg.header.stamp.sec, msg.header.stamp.nanosec)
        print("name    ：", list(msg.name))
        print("position：", list(msg.position))
        print("velocity：", list(msg.velocity))
        print("effort  ：", list(msg.effort), "\n", flush=True)

    node.create_subscription(JointState, TOPIC, receive, 10)
    node.create_timer(PRINT_INTERVAL, show)
    print("监听", TOPIC, "，每 0.1 秒打印一次，Ctrl+C 退出。", flush=True)
    print("各数组按 name 顺序对应；夹指位置为米，旋转关节位置为弧度。", flush=True)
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
