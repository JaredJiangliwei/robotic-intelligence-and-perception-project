#!/usr/bin/env python3

from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
import time

def main():

    bot = InterbotixManipulatorXS(
        "px100",
        "arm",
        "gripper"
    )

    PRE_GRASP_JOINTS = [0, -0.1979, -1.3775, 0.1212]
    TILT_PRE_GRASP_JOINTS = [1.1106, -0.2700, -1.3790, 0.1166]
    TILT_DOWN_JOINTS = [1.1014,-0.1549, 0.9050, 0.5246]
    HOME_JOINTS = [-0.0445, -0.2991, 0.7409, 1.0661]
    try:

        bot.arm.set_joint_positions(TILT_DOWN_JOINTS)
        time.sleep(1)
        #bot.gripper.release()216.5  44.4 303.1
        
        bot.arm.set_joint_positions(TILT_PRE_GRASP_JOINTS)
        # bot.gripper.grasp()
        time.sleep(1)
        
        bot.arm.set_joint_positions(PRE_GRASP_JOINTS)

        # TO DO: do the grasping 

        bot.arm.set_joint_positions(PRE_GRASP_JOINTS)
        bot.arm.set_joint_positions(TILT_PRE_GRASP_JOINTS)
        bot.arm.set_joint_positions(TILT_DOWN_JOINTS)
        bot.arm.set_joint_positions(HOME_JOINTS)
        print("夹爪已执行闭合指令")

    finally:

        bot.shutdown()

if __name__ == "__main__":
    main()