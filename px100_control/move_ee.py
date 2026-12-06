#!/usr/bin/env python3

from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS


def main():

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