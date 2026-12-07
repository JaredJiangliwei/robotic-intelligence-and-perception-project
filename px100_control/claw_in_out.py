#!/usr/bin/env python3
import time
from interbotix_xs_msgs.msg import JointSingleCommand
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS

def main():
    bot = InterbotixManipulatorXS("px100", "arm", "gripper")

    try:
        #bot.gripper.grasp(10) 
        bot.gripper.release(10)
       # bot.gripper.release()  # 立即释放夹爪
       # time.sleep(10)  # 等待一段时间，确保夹爪完全释放

    except Exception as e:
        print(f"运动过程中发生错误：{e}")

    finally:
        try:
            bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=0.0))
            time.sleep(0.2)
        finally:
            bot.shutdown()


if __name__ == "__main__":
    main()