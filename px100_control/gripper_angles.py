#!/usr/bin/env python3
"""当前位置模式夹爪接口，供 simple_pick.py 和 simple_release.py 导入。

OPEN_ANGLE/CLOSE_ANGLE 是夹爪电机角度，单位 rad，修改目标只需调整这两个常量。
set_position_mode(bot) 设置一秒时间曲线，open_gripper/close_gripper 直接发布 JointSingleCommand。
夹爪模式通过寄存器核对为 3 后才发位置。等待 1.2 秒后函数返回，不检查真实开口或物块接触。
bot 需已连接且驱动可用，构造时 gripper_name=None，调用方负责连接生命周期。
position 模式的 cmd=0 是角度目标 0 rad，退出时应关闭通信并保持最后目标。
切换模式前停止其他夹爪控制程序；原有 PWM 力度参数与 release/grasp 不能用于这些位置调用。
"""
import time

OPEN_ANGLE = 1.36
CLOSE_ANGLE = 0.7

from interbotix_xs_msgs.msg import JointSingleCommand
from interbotix_xs_msgs.srv import OperatingModes, RegisterValues


def _wait(bot, future):
    """等待 SDK 异步服务响应，最多三秒；超时或服务异常向调用方报错。"""
    deadline = time.monotonic() + 3.0
    while not future.done() and time.monotonic() < deadline:
        bot.core.executor.spin_once_until_future_complete(future=future, timeout_sec=0.1)
    if not future.done():
        raise RuntimeError("夹爪驱动响应超时")
    return future.result()


def _check_position_mode(bot):
    """读取夹爪 Operating_Mode，要求返回单个值 3，防止弧度被当作 PWM。"""
    future = bot.core.srv_get_reg.call_async(RegisterValues.Request(
        cmd_type="single", name="gripper", reg="Operating_Mode"))
    result = _wait(bot, future)
    if list(result.values) != [3]:
        raise RuntimeError("请先调用 set_position_mode(bot)，把夹爪切到位置模式")


def set_position_mode(bot):
    """设置 gripper 为 position，采用 1000 ms 运动、250 ms 加减速时间。
    
    调用驱动服务并确认 Operating_Mode=3。模式切换涉及电机配置，需要驱动在线。
    函数只配置模式，不发布打开/闭合目标，不管理 bot 的创建与退出。
    """
    # 请先停止其他控制夹爪的程序，再切换模式。
    future = bot.core.srv_set_op_modes.call_async(OperatingModes.Request(
        cmd_type="single", name="gripper", mode="position",
        profile_type="time", profile_velocity=1000, profile_acceleration=250))
    _wait(bot, future)
    _check_position_mode(bot)


def open_gripper(bot):
    """核对 position 模式，发布 OPEN_ANGLE（rad），等待 1.2 秒后返回 None；无实测到位确认。"""
    _check_position_mode(bot)
    bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=OPEN_ANGLE))
    time.sleep(1.2)


def close_gripper(bot):
    """核对 position 模式，发布 CLOSE_ANGLE（rad），等待 1.2 秒后返回 None；无物块接触确认。"""
    _check_position_mode(bot)
    bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=CLOSE_ANGLE))
    time.sleep(1.2)
