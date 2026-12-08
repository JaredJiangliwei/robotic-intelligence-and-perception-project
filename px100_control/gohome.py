#!/usr/bin/env python3
"""将机械臂移动到文件内定义的 HOME_JOINTS，单位 rad。

使用 gripper_name=None 初始化，兼容当前 position 夹爪，程序不发送夹爪目标。
单次关节指令直接返回 HOME，未使用 simple_pick 的分步路线或碰撞检查。
set_joint_positions 返回值未在此例中检查，终端成功文字不能作为编码器到位证据。
"""
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS


def main():
    """创建无官方夹爪模块的 bot，发送自定义 HOME 四关节目标，最后关闭通信。"""
    bot = InterbotixManipulatorXS("px100", "arm", None)

    # 你定义的“home”姿态（弧度）
    HOME_JOINTS = [-0.0445, -0.2991, 0.7409, 1.0661]

    try:
        print("正在返回自定义初始位置...")

        # 第一个参数是关节位置列表，第二个参数是移动时间（秒）
        bot.arm.set_joint_positions(HOME_JOINTS)

        print("机械臂已返回自定义初始位置！")

    except Exception as e:
        print(f"运动过程中发生错误：{e}")

    finally:
        bot.shutdown()


if __name__ == "__main__":
    main()