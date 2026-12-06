#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID=23
cd "$(dirname "$0")"
exec /usr/bin/env python3 -u reach_marker.py
