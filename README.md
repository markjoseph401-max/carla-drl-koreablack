# 🚗 Self-Correcting Autonomous Driving DRL

**A production-hardened, 5-stage curriculum SAC agent trained in CARLA 0.9.13, engineered for stability on modern hardware including Blackwell (RTX 50-series) GPUs.**

---

## 📖 What This Is

This project trains an autonomous driving agent using **Soft Actor-Critic (SAC)** reinforcement learning inside the [CARLA](https://carla.org/) simulator. The agent learns entirely from a top-down Bird's Eye View (BEV) semantic segmentation map — no cameras, no LIDAR, no GPS. It starts on empty streets and progressively graduates through 5 increasingly difficult driving scenarios.

The codebase has been **extensively hardened** to solve notorious instabilities in CARLA 0.9.13 (segfaults, sensor deadlocks, library conflicts) and modernized for the **Gymnasium** API standard.

---

## 🧠 How It Works

### Input → Agent → Action

```
CARLA World
    │
    ▼
64×64 BEV Semantic Map (grayscale)
  [Road=1.0, Vehicle=0.8, Pedestrian=0.5, Other=0.0]
    │
    ▼
SAC Agent (CnnPolicy — stable_baselines3)
    │
    ▼
Action: [steer ∈ [-1,1], throttle/brake ∈ [-1,1]]
```

### Reward Function
The agent is rewarded and penalized at each step:
- ✅ **+speed** — reward for moving fast while staying in lane
- ✅ **+lookahead alignment** — reward for heading toward the next waypoint
- ❌ **−lane deviation** — penalty for drifting off center
- ❌ **−jitter** — penalty for erratic steering changes
- ❌ **−10 collision** — hard penalty, episode ends
- ❌ **−10 stuck** — penalty for not moving
- 🚨 **Pedestrian Safety Override** — vehicle brakes automatically if pedestrian detected in front zone (active from Stage 2 onward)

---

## 🎓 5-Stage Curriculum

Training is staged — the agent must hit a **mean episode reward threshold** to graduate to the next stage.

| Stage | Name | Map | Traffic | Weather | Goal Reward | Steps |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 1 | Steering Mastery | Town01 | None | ClearNoon | 200 | 50k |
| 2 | Safety Engine | Town01 | None + Static Obs | ClearNoon | 300 | 150k |
| 3 | Dynamic Traffic | Town03 | 20% | ClearNoon | 400 | 200k |
| 4 | Weather & Friction | Town03 | 20% | Rain | 500 | 200k |
| 5 | The Gauntlet | Town05 | 40% | Dynamic | 600 | 300k |

---

## ⚙️ System Architecture

```
run_curriculum.sh          ← Orchestrator (restarts CARLA between stages)
    └── train_lock.py      ← Process lock (prevents duplicate train runs)
        └── train.py       ← Main training loop (SAC, callbacks, checkpoints)
            ├── carla_env.py        ← Gymnasium Env (CARLA wrapper + BEV perception)
            │   └── CarlaSyncManager   ← Thread-safe sensor data queuing
            │   └── SafetyMonitor      ← Pedestrian override
            ├── curriculum_manager.py  ← Stage configs + RewardThresholdCallback
            └── metrics_logger.py      ← TensorBoard + telemetry snapshots
```

---

## 🖥️ Hardware Requirements

| Component | Minimum | Tested |
|:---|:---|:---|
| GPU | 8GB VRAM (any CUDA GPU) | RTX 5070 Ti (16GB, Blackwell) |
| RAM | 16GB | 64GB |
| CARLA | 0.9.13 | 0.9.13 |
| Python | 3.8 | 3.8 (`carla_modern` env) |

### ⚡ Blackwell GPU Note (RTX 50-Series)
> Standard PyTorch builds **do not yet include** binary kernels for Blackwell (sm_120) architecture.  
> This project uses the **"Master Blackwell Configuration"**:
> - **CARLA + BEV rendering** → runs on GPU (handles 90% of compute load)
> - **SAC policy updates** → runs on CPU (~15ms per update)
>
> Since CARLA's synchronous mode caps environment throughput at **~30 FPS**, the CPU-based SAC update is not the bottleneck. Training speed is effectively identical to a full-GPU setup.

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
# The project requires the 'carla_modern' conda environment (Python 3.8)
# CARLA 0.9.13 must be installed at /workspace/carla_0.9.13

# Install dependencies
conda activate carla_modern
pip install stable-baselines3[extra] gymnasium opencv-python tqdm
```

### 2. Launch the CARLA Simulator

Always start CARLA before any training or test script.

```bash
# Standard headless training mode (GPU-accelerated rendering)
./launch_carla.sh

# With visualization (for watching test.py)
./launch_carla_viz.sh
```

### 3. Run the Full Curriculum (Recommended)

```bash
# Runs all 5 stages sequentially with automatic CARLA restarts
./run_curriculum.sh

# Resume from a specific stage (e.g., resume from Stage 3)
./run_curriculum.sh 3 5
```

### 4. Single Stage Training

```bash
# Train only Stage 1 (50k steps)
python train.py --stage 1

# Debug mode (faster learning params, frequent checkpoints)
python train.py --stage 1 --debug
```

### 5. Debug Training Test (Quick Stability Check)

```bash
# Runs 10k steps with 100-step chunks + live heartbeat logging
python debug_train.py
```

---

## 📁 File Reference

| File | Purpose |
|:---|:---|
| `carla_env.py` | **Core** — Gymnasium wrapper, BEV perception, reward, safety monitor |
| `train.py` | **Brain** — SAC training, model loading/saving, curriculum callbacks |
| `curriculum_manager.py` | Stage configs, `RewardThresholdCallback` for graduation |
| `metrics_logger.py` | `TransparencyCallback` for TensorBoard & telemetry |
| `debug_train.py` | Minimal training loop for quick stability checks |
| `run_curriculum.sh` | Full orchestrator with CARLA restarts and segfault retry |
| `launch_carla.sh` | Launches CARLA headless on GPU (Low quality, no sound) |
| `train_lock.py` | File lock to prevent duplicate training processes |
| `test.py` | Inference/visualization script |

---

## 📊 Outputs

```
outputs/
├── stage_1/
│   ├── tensorboard/       ← TensorBoard logs (run: tensorboard --logdir outputs/)
│   ├── checkpoints/       ← Saved models every N steps
│   └── ppo_agent_stage_1.zip  ← Best model for this stage
├── stage_2/ ...
└── transition_log.txt     ← Log of when each stage was graduated
```

---

## 🔧 Key Engineering Fixes

### 1. Segfault Elimination (Signal 11)
CARLA 0.9.13 crashes when sensors are registered twice. Fixed by making `CarlaSyncManager` the **sole owner** of all sensor callbacks via thread-safe queues. Result: zero crashes during `env.reset()`.

### 2. Gymnasium Modernization
Migrated from legacy `gym` to `gymnasium`. Updated `reset()` to return `(obs, info)` and `step()` to return `(obs, reward, terminated, truncated, info)` — required for SB3 2.x compatibility.

### 3. Blackwell GPU Compatibility
PyTorch has no sm_120 kernels. Solution: force SAC to CPU (`device="cpu"` in `get_sac_agent`), CARLA renders on GPU. Net training speed is unchanged.

### 4. FPS Unlocked
Removed the legacy 10 FPS hard cap. Now runs at **30 FPS** (configurable via `fps` in config dict), matching real-time physics resolution. GPU can support up to ~56 FPS in unlocked mode.

### 5. Library Path Fixes
`LD_LIBRARY_PATH` dynamically set in `run_curriculum.sh` to resolve `libcudnn`, `libcublas`, and CUDA runtime libraries inside the `carla_modern` environment.

---

## 🐛 Known Issues

| Issue | Status | Fix |
|:---|:---:|:---|
| PyTorch sm_120 kernels missing | ⚠️ Pending upstream | CPU fallback in `get_sac_agent` |
| CARLA 0.9.13 + Python > 3.8 segfaults | ✅ Fixed | Use `carla_modern` (Python 3.8) |
| `Invalid session` errors in CARLA log | ✅ Benign | CARLA internal stream warnings, not errors |
| Duplicate `DummyVecEnv` wrapping | ✅ Fixed | Removed from `train.py` |

---

## 📜 Technical Notes

- **BEV Resolution**: 64×64 grayscale (`np.uint8`), processed by `CnnPolicy`
- **Observation Space**: `Box(0, 255, (64, 64, 1), uint8)` 
- **Action Space**: `Box(-1.0, 1.0, (2,), float32)` → `[steer, throttle_brake]`
- **SAC Buffer**: 50,000 transitions, batch size 256, learning starts at 200 steps
- **Sync Mode**: `fixed_delta_seconds = 1/fps` for deterministic physics

---

*Branch: `koreablack` | CARLA 0.9.13 | Python 3.8 | Stable-Baselines3 2.x | Gymnasium 1.x*  
*Maintained by the Autonomous Driving DRL Team (2026)*
