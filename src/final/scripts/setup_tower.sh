#!/usr/bin/env bash
# One-time setup of a watchtower laptop (native Ubuntu 22.04 + ROS 2 Humble, NVIDIA GPU).
# Builds a Python env with torch, ultralytics, onnxruntime-gpu and Depth Anything 3 that
# can also import ROS (rclpy comes from /opt/ros via PYTHONPATH when ROS is sourced).
#
#   bash ~/turtlebot3_ws/src/final/scripts/setup_tower.sh
#   TOWER_ENV=~/somewhere bash setup_tower.sh      # different env location
#
# Needs ~8 GB of disk (torch + CUDA libraries, Depth Anything 3 code; its ~1.3 GB weights
# download on the first run of the node).
set -euo pipefail
ENV=${TOWER_ENV:-$HOME/tower_env}
DA3_DIR=${DA3_DIR:-$HOME/depth-anything-3}

python3 --version | grep -q "3.10" || { echo "Expected Python 3.10 (Ubuntu 22.04 / Humble)"; exit 1; }
[ -d "$ENV" ] || python3 -m venv --system-site-packages "$ENV"
PIP="$ENV/bin/pip"
"$PIP" install -q --upgrade pip
"$PIP" install "numpy<2"                       # ROS Humble and Depth Anything 3 both need numpy 1.x
"$PIP" install torch torchvision xformers      # CUDA 12 wheels from PyPI
[ -d "$DA3_DIR" ] || git clone https://github.com/ByteDance-Seed/Depth-Anything-3 "$DA3_DIR"
"$PIP" install -e "$DA3_DIR"
"$PIP" install "numpy<2" opencv-python addict ultralytics==8.4.208 "onnxruntime-gpu[cuda,cudnn]"

"$ENV/bin/python" - <<'EOF'
import numpy, torch, ultralytics, onnxruntime, depth_anything_3
print("numpy", numpy.__version__, "| torch", torch.__version__, "CUDA", torch.cuda.is_available(),
      "| ultralytics", ultralytics.__version__, "| onnxruntime", onnxruntime.get_available_providers()[:2])
EOF
echo "Done. Start a tower with: ~/turtlebot3_ws/src/final/scripts/start_tower.sh"
