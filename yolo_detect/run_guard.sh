#!/bin/bash
# 启动 stop sign / 红绿灯识别节点（只打印，不控制底盘）。
#
# 默认把这台机器的第 6、7 两个核留给它，并降低优先级 —— 别人在用相机/跑自己的节点时
# 不会被它抢满 CPU。想换核：GUARD_CPUS=4,5 ./run_guard.sh
# 想放开限制：GUARD_CPUS=all ./run_guard.sh
#
# 机器很忙时再加 --process-fps 3，每秒只算 3 帧，占用可以压到半个核以下。

export ROS_DOMAIN_ID=23
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
source /opt/ros/humble/setup.bash
source "$HOME/ros2_ws/install/setup.bash" 2>/dev/null

cd "$(dirname "$0")" || exit 1
CPUS="${GUARD_CPUS:-6,7}"

if [ "$CPUS" = "all" ]; then
  exec nice -n 10 python3 traffic_guard.py "$@"
else
  exec nice -n 10 taskset -c "$CPUS" python3 traffic_guard.py "$@"
fi
