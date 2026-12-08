"""早期读取官方 get_ee_pose() 的 4x4 末端位姿矩阵。导入即创建机械臂对象，旧夹爪初始化可能与 position 模式冲突。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。
"""
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS

bot = InterbotixManipulatorXS("px100", "arm", "gripper")
try:
    print(bot.arm.get_ee_pose())   # 4x4 齐次矩阵，平移在最后一列
finally:
    bot.shutdown()
