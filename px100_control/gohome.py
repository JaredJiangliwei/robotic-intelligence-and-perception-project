#!/usr/bin/env python3
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS


def main():
    bot = InterbotixManipulatorXS("px100", "arm", "gripper")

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