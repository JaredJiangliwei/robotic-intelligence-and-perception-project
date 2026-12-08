#!/usr/bin/env python3
"""标定使用的编码器反馈工具，含串口所有权检查、总线读取和 ROS 反馈接口，部分操作涉及力矩。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
PX100 encoder feedback for assisted calibration. Default operations are reads.
"""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ARM = ("waist", "shoulder", "elbow", "wrist_angle")


def signed32(value):
    return value - (1 << 32) if value & (1 << 31) else value


def xl430_angle(value):
    # DYNAMIXEL Workbench XL model limits are 0, 2048, 4096 at -pi, 0, +pi.
    # Present_Position already includes the hardware homing offset and drive direction.
    # Preserve signed multi-turn values exactly as xs_driver does.
    return (signed32(value) - 2048) * (math.pi / 2048)


def ee_pose(angles):
    import modern_robotics as mr
    from interbotix_xs_modules.xs_robot.mr_descriptions import px100
    if len(angles) != 4 or not all(math.isfinite(q) for q in angles):
        raise ValueError("PX100 requires four finite measured joint angles")
    return mr.FKinSpace(px100.M, px100.Slist, angles)


def port_owners(path):
    result = subprocess.run(["fuser", str(path)], capture_output=True, text=True)
    if result.returncode not in (0, 1) or result.stderr.strip().rstrip(":") not in ("", str(path)):
        raise RuntimeError("无法核实串口使用者：" + result.stderr.strip())
    return {int(s) for s in result.stdout.split()}


class EncoderBus:
    def __init__(self, stack, path):
        import fcntl
        import termios
        import yaml
        from dynamixel_sdk import GroupSyncRead, PacketHandler, PortHandler
        with Path(path).open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        motors = config["motors"]
        if (tuple(config["groups"]["arm"]) != ARM or config.get("shadows") or config.get("sisters")
                or any(m.get("Secondary_ID", 255) != 255 for m in motors.values())):
            raise ValueError("此读数工具只支持独立四轴的 PX100 电机配置")
        ids = [m["ID"] for m in motors.values()]
        if len(set(ids)) != len(ids) or not all(isinstance(i, int) and 0 <= i < 253 for i in ids):
            raise ValueError("电机配置中的 ID 无效或重复")
        self.ids = [motors[n]["ID"] for n in ARM]
        if any(motors[n]["Baud_Rate"] != 3 for n in ARM):
            raise ValueError("此 PX100 读取器要求使用控制台配置的 1 Mbps 总线")
        device = Path(config["port"]).resolve(strict=True)
        if not device.is_char_device() or port_owners(device):
            raise RuntimeError(f"串口 {device} 非空闲，请先确认已有驱动的 ROS 域与命名空间")
        self.port = PortHandler(str(device))
        if not self.port.setBaudRate(1000000):
            raise RuntimeError(f"无法打开 {device}，请检查串口权限")
        stack.callback(self.port.closePort)
        # Block competing opens (including non-cooperating TTY clients) until our close.
        fcntl.ioctl(self.port.ser.fileno(), termios.TIOCEXCL)
        if port_owners(device) - {os.getpid()}:
            raise RuntimeError(f"{device} 同时有其他进程打开，请先核对")
        self.packet = PacketHandler(2.0)
        self.lock = threading.Lock()
        self.sync = GroupSyncRead(self.port, self.packet, 132, 4)
        for name, ident in zip(ARM, self.ids):
            model = self.read(ident, 0, 2)
            if model != 1060:
                raise ValueError(f"{name} ID={ident} 不是 XL430-W250，型号为 {model}")
            drive = self.read(ident, 10, 1)
            mode = self.read(ident, 11, 1)
            offset = signed32(self.read(ident, 20, 4))
            if (drive & 1) != (motors[name]["Drive_Mode"] & 1) or mode not in (3, 4):
                raise ValueError(f"{name} 的实际方向或工作模式与位置编码器配置不符：{drive}, {mode}")
            if "Homing_Offset" in motors[name] and offset != motors[name]["Homing_Offset"]:
                raise ValueError(f"{name} 的实际 Homing_Offset 与配置不符")
            if not self.sync.addParam(ident):
                raise RuntimeError(f"无法将 {name} 加入同步读取")
            print(f"{name}: ID={ident}, drive={drive}, mode={mode}, homing_offset={offset}", flush=True)

    def check(self, comm, error=0):
        if comm != 0 or error:
            text = self.packet.getTxRxResult(comm) if comm != 0 else self.packet.getRxPacketError(error)
            raise RuntimeError("DYNAMIXEL 通信错误：" + str(text))

    def read(self, ident, address, size):
        read = {1: self.packet.read1ByteTxRx, 2: self.packet.read2ByteTxRx,
                4: self.packet.read4ByteTxRx}[size]
        value, comm, error = read(self.port, ident, address)
        self.check(comm, error)
        return value

    def positions(self):
        with self.lock:
            self.check(self.sync.txRxPacket())
            if not all(self.sync.isAvailable(i, 132, 4) for i in self.ids):
                raise RuntimeError("本次采样缺少部分关节的编码器值")
            return [xl430_angle(self.sync.getData(i, 132, 4)) for i in self.ids]

    def torque(self):
        with self.lock:
            return [self.read(i, 64, 1) for i in self.ids]

    def release(self):
        with self.lock:
            for i in self.ids:
                if self.read(i, 64, 1):
                    self.check(*self.packet.write1ByteTxRx(self.port, i, 64, 0))


class Feedback:
    def __init__(self, node, name):
        self.node = node
        self.namespace = "/" + name.strip("/")
        self.topic = self.namespace + "/joint_states"
        self.bus = None
        self.source = ""
        self.last = None
        self.last_stamp = 0

    def receive(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        age = (self.node.get_clock().now().nanoseconds - stamp) / 1e9
        if not -0.05 <= age < 0.3 or len(msg.name) != len(msg.position):
            return
        values = dict(zip(msg.name, msg.position))
        if all(math.isfinite(values.get(n, math.nan)) for n in ARM):
            self.last = [values[n] for n in ARM]
            self.last_stamp = stamp

    def call(self, service_type, suffix, request):
        import rclpy
        client = self.node.create_client(service_type, self.namespace + "/" + suffix)
        try:
            if not client.wait_for_service(timeout_sec=2.):
                raise RuntimeError(f"缺少 {suffix} 服务")
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self.node, future, timeout_sec=3.)
            if not future.done() or future.result() is None:
                raise RuntimeError(f"{suffix} 没有返回响应")
            return future.result()
        finally:
            self.node.destroy_client(client)

    def torque(self):
        if self.bus is not None:
            return self.bus.torque()
        from interbotix_xs_msgs.srv import RegisterValues
        values = []
        for joint in ARM:
            req = RegisterValues.Request(cmd_type="single", name=joint, reg="Torque_Enable")
            reply = self.call(RegisterValues, "get_motor_registers", req).values
            if len(reply) != 1 or reply[0] not in (0, 1):
                raise RuntimeError(f"无法确认 {joint} 当前力矩状态")
            values.append(reply[0])
        return values

    def release_arm(self):
        status = self.torque()
        print("当前四轴力矩：" + str(dict(zip(ARM, status))), flush=True)
        if status == [0] * 4:
            print("四轴已卸力。手动移动时请托住机械臂。", flush=True)
            return True
        if not sys.stdin.isatty():
            raise RuntimeError("现场交互终端才可解除力矩")
        reply = input("请先托住机械臂。输入 release 后四轴将卸力，可能下落；"
                      "夹爪保持原状，结束时也不会自动上力。回车跳过：")
        if reply.strip() != "release":
            print("未解除力矩，请勿强行拖动机械臂。", flush=True)
            return False
        try:
            if self.bus is not None:
                self.bus.release()
            else:
                from interbotix_xs_msgs.srv import TorqueEnable
                for name in ARM:
                    req = TorqueEnable.Request(cmd_type="single", name=name, enable=False)
                    self.call(TorqueEnable, "torque_enable", req)
            if self.torque() != [0] * 4:
                raise RuntimeError("四轴力矩回读未全部归零")
        except Exception as error:
            raise RuntimeError(f"请继续托住机械臂。卸力操作可能仅部分完成：{error}") from error
        print("四轴力矩回读均为 0，可以托住机械臂进行手动标定。", flush=True)
        return True


def ensure_feedback(stack, robot_name="px100"):
    """Use the existing default ROS context or initialize one for the supplied stack."""
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    if not rclpy.ok():
        rclpy.init(args=[])
        def close_context():
            if rclpy.ok():
                rclpy.shutdown()
        stack.callback(close_context)
    node = rclpy.create_node("px100_encoder_reader_" + str(os.getpid()))
    stack.callback(node.destroy_node)
    feedback = Feedback(node, robot_name)
    node.create_subscription(JointState, feedback.topic, feedback.receive, qos_profile_sensor_data)
    end = time.monotonic() + 2.5
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    endpoints = node.get_publishers_info_by_topic(feedback.topic)
    if endpoints:
        if (len(endpoints) != 1 or endpoints[0].node_name != "xs_sdk"
                or endpoints[0].node_namespace != feedback.namespace or feedback.last is None
                or node.get_clock().now().nanoseconds - feedback.last_stamp > 300_000_000):
            raise RuntimeError(f"{feedback.topic} 的发布者或新鲜的实物四轴反馈未通过核验")
        # The simulator uses the same node name. A real driver also needs to own the physical port.
        import yaml
        config = Path(get_package_share_directory("interbotix_xsarm_control")) / "config/px100.yaml"
        with config.open(encoding="utf-8") as stream:
            device = Path(yaml.safe_load(stream)["port"]).resolve(strict=True)
        owners = port_owners(device)
        if not any(Path(f"/proc/{pid}/exe").resolve().name == "xs_sdk" for pid in owners):
            raise RuntimeError("当前 joint_states 来自 xs_sdk，但未找到持有实物串口的 xs_sdk 进程")
        feedback.source = "已有实物 xs_sdk"
    else:
        config = Path(get_package_share_directory("interbotix_xsarm_control")) / "config/px100.yaml"
        bus = EncoderBus(stack, config)
        feedback.bus = bus
        pub = node.create_publisher(JointState, feedback.topic, 5)
        finished = threading.Event()
        def publish():
            msg = JointState()
            msg.name = list(ARM)
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.position = bus.positions()
            pub.publish(msg)
            feedback.last = list(msg.position)
            feedback.last_stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        publish()
        def work():
            last_warning = -math.inf
            while not finished.wait(0.05):
                try:
                    publish()
                except (OSError, RuntimeError) as error:
                    if time.monotonic() - last_warning > 2.:
                        node.get_logger().warning(str(error))
                        last_warning = time.monotonic()
        worker = threading.Thread(target=work, name="px100_encoder_read", daemon=True)
        worker.start()
        stack.callback(worker.join)
        stack.callback(finished.set)
        feedback.source = "独占串口的实物编码器读取器"
    print(f"{feedback.source}，关节反馈话题 {feedback.topic}", flush=True)
    return feedback


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-name", default="px100")
    parser.add_argument("--release-arm", action="store_true", help="现场确认后解除四轴力矩")
    parser.add_argument("--watch", action="store_true", help="维持反馈话题，Ctrl+C 结束")
    args = parser.parse_args()
    try:
        with ExitStack() as stack:
            feedback = ensure_feedback(stack, args.robot_name)
            print("当前 base_from_ee_gripper（平移单位米）\n", ee_pose(feedback.last), flush=True)
            if args.release_arm:
                feedback.release_arm()
            if args.watch:
                print("保持编码器反馈，Ctrl+C 结束。", flush=True)
                while True:
                    time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        sys.exit(str(error))
