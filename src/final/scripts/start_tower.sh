#!/usr/bin/env bash
# Start a watchtower node with the env from setup_tower.sh. Extra args are ROS parameters:
#
#   start_tower.sh -p tower_id:=tower1 -p tower_x:=3.0 -p tower_y:=1.5 -p tower_z:=1.2 \
#                  -p tower_yaw_deg:=180 -p tower_pitch_deg:=20 -p hfov_deg:=60
#
# The laptop must be on the robot's ROS network (same ROS_DOMAIN_ID, RMW and DDS config).
set -eo pipefail
ENV=${TOWER_ENV:-$HOME/tower_env}
WS=${WS:-$HOME/turtlebot3_ws}
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
exec "$ENV/bin/python" -m final.fire_tower_node --ros-args "$@"
