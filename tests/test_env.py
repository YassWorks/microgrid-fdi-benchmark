import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.env.smart_microgrid_env import SmartMicrogridEnv
import numpy as np


def run_episode(env, steps=50):
    obs, _ = env.reset()

    total_reward = 0

    print("\n===== START EPISODE =====\n")

    for t in range(steps):
        # Sample random action (baseline behavior)
        action = env.action_space.sample()

        obs, reward, done, _, info = env.step(action)

        # Extract internal useful values from observation
        time = obs[0]
        soc = obs[1]

        # Log interpretation
        print(f"Step {t}")
        print(f"Time: {time}")
        print(f"Battery SOC: {soc:.3f}")
        print(f"Reward: {reward:.3f}")

        # Track metrics
        total_reward += reward

        # Heuristic interpretation of reward
        if reward < -50:
            print("Warning: High penalty (possible energy deficit or high cost)")

        if soc < 0.2:
            print("Warning: Battery critically low")

        if soc > 0.8:
            print("Battery almost full")

        print("-" * 40)

        if done:
            break

    print("\n===== EPISODE SUMMARY =====")
    print(f"Total Reward: {total_reward:.3f}")
    print(f"Average Reward: {total_reward / (t + 1):.3f}")
    print(f"Steps executed: {t + 1}")


if __name__ == "__main__":
    env = SmartMicrogridEnv()

    # Run multiple episodes to observe variability
    for episode in range(3):
        print(f"\n\n######## EPISODE {episode} ########")
        run_episode(env, steps=50)
