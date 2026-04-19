import sys
sys.path.insert(0, '.')

from pathlib import Path

import numpy as np
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import load_config, build_components_and_action

CONFIG_PATH = Path(__file__).parent / "app" / "src" / "config" / "components.json"


def test_example_usage():
    config = load_config(CONFIG_PATH)
    components, action = build_components_and_action(config)

    system = MicrogridSystem(components)
    env = MicrogridEnv(system)
    
    # Run episode
    obs, info = env.reset()
    print(f"System: {type(system).__name__}")
    print(f"Env: {type(env).__name__}")
    print(f"Components: {list(components.keys())}")
    
    # Run multiple steps
    total_reward = 0
    for step in range(3):
        obs, reward, done, _, _ = env.step(action)
        print(f"Step {step + 1}: Reward = {reward:.4f}, Done = {done}")
        print(f"Observation: {obs}")
        print(f"Info: {info}")
        print("-" * 40)
        total_reward += reward
    
    print(f"Ran {step + 1} steps, total reward: {total_reward:.4f}")


def main():
    try:
        test_example_usage()
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
