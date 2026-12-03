#!/usr/bin/env bash
# Start everything that runs on the Jetson: fire_detector.py on the host OS (GPU),
# then jetson.launch.py inside the ros_bridge container. Ctrl+C stops both.
#
#   ~/start_jetson.sh towers:=tower1,tower2                          # args go to jetson.launch.py
#   STREAM_PORT=0 ~/start_jetson.sh bringup:=false      # no browser view, bringup already up
set -euo pipefail

CONTAINER=${CONTAINER:-ros_bridge}
YOLO_DIR=${YOLO_DIR:-$HOME/yolo}
PYTHON=${PYTHON:-$HOME/yolo-env/bin/python}   # the venv has torch + TensorRT (GPU)
STREAM_PORT=${STREAM_PORT:-8081}              # browser view at http://<jetson-ip>:PORT/, 0 = off

if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" != "true" ]; then
  echo "Starting container $CONTAINER ..."
  docker start "$CONTAINER" >/dev/null
fi

det_args=()
[ "$STREAM_PORT" != "0" ] && det_args+=(--stream "$STREAM_PORT")
echo "Starting fire_detector.py (log: /tmp/fire_detector.log) ..."
"$PYTHON" "$YOLO_DIR/fire_detector.py" "${det_args[@]}" > /tmp/fire_detector.log 2>&1 &
DET_PID=$!
trap 'kill -INT $DET_PID 2>/dev/null; wait $DET_PID 2>/dev/null; echo "fire_detector stopped."' EXIT

docker exec -it "$CONTAINER" bash -c '
  source /opt/ros/humble/setup.bash
  source /ros_ws/turtlebot3_ws/install/setup.bash
  source /ros_ws/ENEE408I/install/setup.bash
  exec ros2 launch final jetson.launch.py "$@"' _ "$@"
