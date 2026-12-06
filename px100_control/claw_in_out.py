#!/usr/bin/env python3
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS

def main():
    bot = InterbotixManipulatorXS("px100", "arm", "gripper")

    try:
        bot.gripper.release()

    except Exception as e:
        print(f"运动过程中发生错误：{e}")

    finally:
        bot.shutdown()


if __name__ == "__main__":
    main()