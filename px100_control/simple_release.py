#!/usr/bin/env python3
"""当前物块放置入口，使用 position 模式张爪，随后返回自定义 HOME。

release_at(x_mm, y_mm) 为独立调用入口，内部创建 bot 并在结束时关闭连接。
release_the_cube(bot, x_mm, y_mm) 复用调用方的 bot，连接由调用方关闭。
X/Y 是 px100/base_link 下的毫米坐标，EE 高度固定为 Z_M 米。
程序遍历 SDK pitch，从爪尖朝下开始，选首个可达解。移动指令被接受并等待计划时间后张爪。
之后向 HOME_JOINTS 返回，夹爪保持 OPEN_ANGLE。返回 True 表示指令流程完成，False 表示解算或发送失败。
驱动、模式服务等异常会向调用方抛出。此处不包含接触确认、障碍物规划或抬升退让路线。
依赖同目录 gripper_angles.py；原有 bot 应使用 InterbotixManipulatorXS('px100', 'arm', None)。
"""
import math
import os

from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from gripper_angles import set_position_mode, open_gripper, OPEN_ANGLE


# 返回姿态，单位弧度。
HOME_JOINTS = [-0.0445, -0.2991, 0.7409, 1.0661]
Z_M = 0.1  # 放置时的 EE 高度，单位米
MOVE_SECONDS = 5.0


def release_the_cube(bot, x_mm, y_mm):
    """使用已有 bot，在给定基座 X/Y（mm）放置物块并返回 HOME。
    
    高度使用本文件 Z_M（m）。函数设置夹爪 position 模式和 MOVE_SECONDS 运动时间。
    SDK pitch 从 +90 度向 -90 度按 1 度遍历，yaw 由目标 X/Y 自动确定。
    选首个解后发送放置位置，发送成功并阻塞等待计划时间后 open_gripper，再向 HOME_JOINTS 移动。
    两段移动均发送成功则返回 True，未找到解、位置指令拒绝或回 HOME 拒绝返回 False。
    回 HOME 拒绝时物块可能已经释放。驱动、模式切换等异常会抛给调用方。
    夹爪保持 OPEN_ANGLE，连接由调用方关闭；该函数不包含实测到位确认或避障规划。
    """
    x = x_mm / 1000
    y = y_mm / 1000
    z = Z_M
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("X、Y 必须是有效数值")
    set_position_mode(bot)
    # 外部程序可能使用过短周期移动，这里先恢复本次解算和移动的时间。
    bot.arm.set_trajectory_time(moving_time=MOVE_SECONDS, accel_time=1.0)

    # +90° 爪尖朝下，0° 水平，-90° 爪尖朝上
    # 不指定 yaw，SDK 根据 X/Y 自动确定底座朝向；这里只求解，不移动。
    for angle in range(90, -91, -1):
        pitch = math.radians(angle)
        joints, success = bot.arm.set_ee_pose_components(
            x=x, y=y, z=z, roll=0, pitch=pitch, execute=False
        )

        if success:
            print("找到可用姿态，pitch =", angle, "度")
            print("关节角 =", joints)
            # 默认 blocking=True，等待计划时间；sent 仅表示指令被接口接受。
            sent = bot.arm.set_joint_positions(joints)
            if sent:
                print(f"张开夹爪到 {OPEN_ANGLE} rad，放下物块", flush=True)
                open_gripper(bot)
                print("返回自定义 HOME，夹爪保持张开", flush=True)
                sent_home = bot.arm.set_joint_positions(HOME_JOINTS)
                if not sent_home:
                    print("物块已释放，但返回 HOME 的指令被拒绝")
                    return False
                print("放置和返回 HOME 的动作指令已执行完", flush=True)
                return True
            else:
                print("移动指令被拒绝")
                return False

    print("所有 pitch 都尝试过了，无法到达指定位置")
    return False


def release_at(x_mm, y_mm):
    """只传毫米 X/Y 的独立放置入口，返回 release_the_cube 的 True/False。
    
    负责创建 gripper_name=None 的 bot，正常返回或报错时均调用 shutdown。
    适合尚未持有机械臂连接的程序；已有 bot 时调用 release_the_cube 复用连接。
    需要原有 ROS/Interbotix 环境，ROS_DOMAIN_ID 未设置时默认 23。
    """
    os.environ.setdefault("ROS_DOMAIN_ID", "23")
    bot = InterbotixManipulatorXS("px100", "arm", None)
    try:
        return release_the_cube(bot, x_mm, y_mm)
    finally:
        # 位置模式保持最后目标，退出时清理通信。
        bot.shutdown()


def main():
    """直接运行文件时，使用下方 x_mm/y_mm 示例坐标执行放置和返回。"""
    x_mm = 200
    y_mm = 100
    release_at(x_mm, y_mm)


if __name__ == "__main__":
    main()
