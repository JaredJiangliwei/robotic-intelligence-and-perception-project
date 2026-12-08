#!/usr/bin/env python3
"""早期夹爪试验脚本，当前保留作为接口迁移记录。

文件导入 gripper_angles，但仍通过官方 PWM 夹爪模块创建 bot，并在退出时发布 cmd=0。
这与当前位置模式流程冲突，position 下 cmd=0 会成为角度目标；不要把本文件当作当前夹爪入口。
当前使用 gripper_angles 的 set_position_mode/open_gripper/close_gripper，示例见 README.md。
"""
import time
from interbotix_xs_msgs.msg import JointSingleCommand
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from gripper_angles import set_position_mode, open_gripper, close_gripper

def main():
    """早期夹爪试验入口，包含旧 PWM 初始化和退出 cmd=0，请先阅读模块兼容性说明。"""
    bot = InterbotixManipulatorXS("px100", "arm", "gripper")

    try:
        set_position_mode(bot)  # 驱动启动后设置一次位置模式
        #bot.gripper.grasp(10) 
        #bot.gripper.release()
        open_gripper(bot)   # 打开到约 1.0 rad
       # bot.gripper.release()  # 立即释放夹爪
       # time.sleep(10)  # 等待一段时间，确保夹爪完全释放

    except Exception as e:
        print(f"运动过程中发生错误：{e}")

    finally:
        try:
            bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=0.0)) #to delete
            time.sleep(0.2)
        finally:
            bot.shutdown()


if __name__ == "__main__":
    main()