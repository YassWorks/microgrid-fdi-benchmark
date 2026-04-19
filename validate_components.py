import sys
sys.path.insert(0, '.')

import numpy as np
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.generation.wind import WindProduction
from app.src.env.components.generation.chp import CHPProduction
from app.src.env.components.storage.battery import Battery
from app.src.env.components.load.critical_load import CriticalLoadComponent
from app.src.env.components.load.flexible_load import FlexibleLoadComponent
from app.src.env.components.external.pricing import PriceData
from app.src.env.components.external.weather import WeatherData
from app.src.env.components.grid.state_grid import StateGrid
from app.src.env.components.ems.determinisitc_ems import DeterministicEMS
from app.src.env.microgrid import MicrogridEnv

def test_example_usage():

    components = {
        "solar_1": SolarProduction("solar_1", {"capacity_kw": 100}),
        "solar_2": SolarProduction("solar_2", {"capacity_kw": 50}),
        "wind_1": WindProduction("wind_1", {"capacity_kw": 80, "wind_speed": 10}),
        "chp_1": CHPProduction("chp_1", {"capacity_kw": 40}),
        "chp_2": CHPProduction("chp_2", {"capacity_kw": 60}),
        "load_1": CriticalLoadComponent("load_1", {}),
        "load_2": FlexibleLoadComponent("load_2", {}),
        "price": PriceData("price", {}),
        "weather": WeatherData("weather", {}),
        "grid": StateGrid("grid", {"max_import_kw": 1000, "max_export_kw": 500}),
        "battery_1": Battery("battery_1", {
            "capacity_kwh": 100,
            "init_soc": 0.5,
            "max_discharge_kw": 20,
        }),
        "battery_2": Battery("battery_2", {
            "capacity_kwh": 180,
            "init_soc": 0.6,
            "max_discharge_kw": 30,
        }),
    }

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
        action = {
            "solar_1": np.array([0.0], dtype=np.float32),
            "solar_2": np.array([0.0], dtype=np.float32),
            "battery_1": np.array([0.3], dtype=np.float32),
            "battery_2": np.array([-0.5], dtype=np.float32),
            "chp_1": np.array([0.5], dtype=np.float32),
            "chp_2": np.array([0.0], dtype=np.float32),
            "load_1": np.array([0.0], dtype=np.float32),
            "load_2": np.array([0.0], dtype=np.float32),
            "grid": np.array([0.0], dtype=np.float32),
            "price": np.array([0.0], dtype=np.float32),
            "weather": np.array([0.0], dtype=np.float32),
            "wind_1": np.array([0.0], dtype=np.float32),
        }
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
