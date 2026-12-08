#!/usr/bin/env python3
"""直接发布夹爪位置。先调用 set_position_mode(bot)，然后调用打开或闭合函数。"""
import time

OPEN_ANGLE = 1.36
CLOSE_ANGLE = 0.7

from interbotix_xs_msgs.msg import JointSingleCommand
from interbotix_xs_msgs.srv import OperatingModes, RegisterValues


def _wait(bot, future):
    deadline = time.monotonic() + 3.0
    while not future.done() and time.monotonic() < deadline:
        bot.core.executor.spin_once_until_future_complete(future=future, timeout_sec=0.1)
    if not future.done():
        raise RuntimeError("夹爪驱动响应超时")
    return future.result()


def _check_position_mode(bot):
    future = bot.core.srv_get_reg.call_async(RegisterValues.Request(
        cmd_type="single", name="gripper", reg="Operating_Mode"))
    result = _wait(bot, future)
    if list(result.values) != [3]:
        raise RuntimeError("请先调用 set_position_mode(bot)，把夹爪切到位置模式")


def set_position_mode(bot):
    """每次驱动启动后设置一次，使用一秒的位置运动曲线。"""
    # 请先停止其他控制夹爪的程序，再切换模式。
    future = bot.core.srv_set_op_modes.call_async(OperatingModes.Request(
        cmd_type="single", name="gripper", mode="position",
        profile_type="time", profile_velocity=1000, profile_acceleration=250))
    _wait(bot, future)
    _check_position_mode(bot)


def open_gripper(bot):
    """直接发布 +1.36 rad 的夹爪电机位置目标。"""
    _check_position_mode(bot)
    bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=OPEN_ANGLE))
    time.sleep(1.2)


def close_gripper(bot):
    """直接发布 +0.7 rad 的夹爪电机位置目标。"""
    _check_position_mode(bot)
    bot.core.pub_single.publish(JointSingleCommand(name="gripper", cmd=CLOSE_ANGLE))
    time.sleep(1.2)
