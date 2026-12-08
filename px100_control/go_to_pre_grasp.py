#!/usr/bin/env python3
"""早期示教姿态往返示例，按斜下、斜上、正前 PRE、原路回 HOME 执行。

四组关节角均为 rad，抓取步骤仍是 TODO，夹爪操作已注释，末尾文字不能证明闭爪发生。
初始化仍创建官方 PWM 夹爪模块，当前位置模式会冲突；当前示教路线在 simple_pick.py 中使用。
"""

from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
import time

def main():

    """直接运行早期示教姿态往返，实际驱动机械臂，夹爪语句为注释。"""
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