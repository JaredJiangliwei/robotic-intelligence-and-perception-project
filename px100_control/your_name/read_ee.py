from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS

bot = InterbotixManipulatorXS("px100", "arm", "gripper")
try:
    print(bot.arm.get_ee_pose())   # 4x4 齐次矩阵，平移在最后一列
finally:
    bot.shutdown()
