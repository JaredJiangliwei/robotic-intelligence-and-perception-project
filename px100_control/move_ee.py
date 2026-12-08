#!/usr/bin/env python3
"""早期固定 XYZ 运动和 PWM 闭爪示例，执行会驱动实物。

位置为接口所需的 m，姿态为 rad。目标写死在 main() 中，执行成功后调用 grasp()。
使用官方 PWM 夹爪初始化与闭合方法，未适配当前位置模式；当前抓取入口为 simple_pick.py。
"""

from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS


def main():

    """使用写死的 XYZ/roll/pitch 求解并执行，随后调用旧 PWM grasp 闭爪。"""
    bot = InterbotixManipulatorXS(
        "px100",
        "arm",
        "gripper"
    )

    try:
        #bot.gripper.release()216.5  44.4 303.1

        joint_positions, success = bot.arm.set_ee_pose_components(
            x=0.216,
            y=0.000,
            z=0.27,
            roll=0/180*3.14159,
            pitch=0/180*3.14159,
            execute=True
        )

        if not success:
            print("第一个目标位置不可达，停止程序！")
            return

        print("已到达第一个目标位置")
        print("关节角度：", joint_positions)

        bot.gripper.grasp()

        print("夹爪已执行闭合指令")

    finally:

        bot.shutdown()

if __name__ == "__main__":
    main()