#!/bin/bash
# run_blackwell_gpu.sh - Orchestrator for Full GPU training on RTX 50-series

# Initialize conda
eval "$(/opt/miniforge3/bin/conda shell.bash hook)"

# 1. Cleanup
echo "🧹 Cleaning up old processes..."
pkill -9 -f carla || true
pkill -9 -f python || true
sleep 2

# 2. Launch CARLA Server (GPU)
echo "🚀 Launching CARLA 0.9.13 (Low Quality, GPU)..."
bash launch_carla.sh &
sleep 15

# 3. Launch Bridge Server (Python 3.8)
echo "🌉 Launching Dual-Process Bridge Server (Python 3.8)..."
conda run -n carla_modern python carla_server_bridge.py &
BRIDGE_PID=$!
sleep 5

# 4. Launch Agent (Python 3.10, GPU)
echo "🔥 Launching Agent (Python 3.10, BLACKWELL GPU)..."
conda run -n carla_py310 python train_gpu_blackwell.py --stage 1

# Cleanup if training ends or fails
kill $BRIDGE_PID
pkill -9 -f carla
