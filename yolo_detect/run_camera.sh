#!/usr/bin/env bash
# 启动 D435i 彩色流
# 注意：本机该固件下开启 IMU(gyro/accel) 会导致设备每 1~2 秒 USB 断线重枚举，
#       彩色流帧率掉到约 1 Hz。必须禁用 IMU。
source /opt/ros/humble/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-23}
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
LOG=${LOG:-/tmp/realsense_cam.log}

stop_cam() {
  pgrep -x realsense2_came | xargs -r kill 2>/dev/null
  sleep 2
  pgrep -x realsense2_came >/dev/null && pgrep -x realsense2_came | xargs -r kill -9
  echo "camera node stopped"
}

case "${1:-start}" in
  stop) stop_cam ;;
  start)
    stop_cam >/dev/null
    setsid nohup ros2 run realsense2_camera realsense2_camera_node --ros-args \
      -p enable_color:=true -p enable_depth:=false \
      -p enable_infra1:=false -p enable_infra2:=false \
      -p pointcloud:=false \
      -p enable_gyro:=false -p enable_accel:=false -p unite_imu_method:=none \
      -p rgb_camera.color_profile:=640x480x30 \
      > "$LOG" 2>&1 < /dev/null &
    disown
    echo "camera started, log: $LOG"
    echo "check: ros2 topic hz /camera/camera/color/image_raw"
    ;;
  *) echo "usage: $0 [start|stop]"; exit 1 ;;
esac