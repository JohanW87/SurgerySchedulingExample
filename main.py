"""
PROJECT: Reinforcement Learning for Surgical Scheduling Workshop
FRAMEWORK: Gymnasium, Stable-Baselines3 (sb3-contrib voor MaskablePPO)
AGENT: Maskable Proximal Policy Optimization (PPO)

GOAL: 
Optimize the assignment of surgeries to available operating blocks. 
The agent must consider duration, deadlines, and capacity.
"""

import gymnasium as gym
import os
import time
import matplotlib.pyplot as plt
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from SurgerySchedulingEnv import SurgerySchedulingEnv

def make_env(render_mode=None):
    """Helper function to initialize and mask the environment."""
    env = SurgerySchedulingEnv(render_mode=render_mode)
    # The ActionMasker wrapper tells SB3 where the 'get_action_mask' function is
    env = ActionMasker(env, lambda e: e.get_action_mask()) 
    return env

def main():
    # 1. Environment initialization
    render_mode = "human"
    env = make_env(render_mode=render_mode)

    # 2. Configure MaskablePPO Agent (or load if available)
    # 'MultiInputPolicy' is required because our observation space is a Dict
    model_path = "ppo_surgery_scheduler"
    tensorboard_log_dir = "tensorboard_logs"
    if os.path.exists(model_path + ".zip"):
        print("Existing model found. Loading...")
        model = MaskablePPO.load(model_path, env=env)
    else:
        model = MaskablePPO(
            "MultiInputPolicy", 
            env, 
            verbose=1, 
            tensorboard_log=tensorboard_log_dir,
            learning_rate=0.0003,
            gamma=0.99 # Discount factor: how important is the far future?
        )

        # 3. Training phase
        print("Starting training for the surgical scheduling agent...")
        model.learn(total_timesteps=100000)
        model.save(model_path)

    # 4. Evaluation and visualization
    print("Training complete. Testing the agent on a new waiting list...")
    obs, _ = env.reset()
    terminated = False
    truncated = False
    
    step_delay_sec = 0.5
    while not (terminated or truncated):
        action_masks = env.action_masks()
        action, _ = model.predict(obs, action_masks=action_masks, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if render_mode == "human":
            env.render()
            time.sleep(step_delay_sec)

    # 5. Show results (visualization already step-by-step)
    print("Schedule generated.")
    if render_mode == "human":
        env.render()
        plt.ioff()
        plt.show()

if __name__ == "__main__":
    main()