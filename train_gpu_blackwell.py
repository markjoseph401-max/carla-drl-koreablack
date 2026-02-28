import os
import argparse
import torch
import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from gym_remote_env import RemoteCarlaEnv
from curriculum_manager import get_carla_curriculum_config
from carla_env import get_sac_agent # Just for the agent config logic

def train_blackwell():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=1, help="Curriculum stage")
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    args = parser.parse_args()
    
    # 1. Load Curriculum Config
    curriculum = get_carla_curriculum_config()
    stage = curriculum[args.stage - 1]
    
    # Force GPU for Agent
    device = "cuda"
    print(f"🔥 Training on BLACKWELL GPU ({torch.cuda.get_device_name(0)})")
    
    # 2. Initialize Remote Environment
    print(f"🚀 Connecting to Remote Environment (Stage {args.stage})...")
    remote_env = RemoteCarlaEnv(stage)
    env = Monitor(remote_env)
    
    # 3. Initialize/Load Agent
    chkpt_dir = f"./outputs/stage_{args.stage}/checkpoints"
    os.makedirs(chkpt_dir, exist_ok=True)
    
    # We'll use the SB3 constructor directly here to ensure best Blackwell compatibility
    model = SAC(
        "CnnPolicy", 
        env, 
        learning_rate=3e-4 if not args.debug else 1e-3, 
        buffer_size=50000,
        learning_starts=200,
        batch_size=256,
        device=device,
        verbose=1,
        tensorboard_log=f"./outputs/stage_{args.stage}/tensorboard"
    )
    
    # 4. Train
    checkpoint_callback = CheckpointCallback(
        save_freq=5000, 
        save_path=chkpt_dir,
        name_prefix=f"carla_stage_{args.stage}"
    )
    
    print(f"📈 Starting Training. Total Steps: {stage['total_timesteps']}")
    model.learn(
        total_timesteps=stage['total_timesteps'],
        callback=checkpoint_callback,
        progress_bar=True
    )
    
    # 5. Save Final
    model.save(f"./outputs/stage_{args.stage}/final_model")
    env.close()

if __name__ == "__main__":
    train_blackwell()
