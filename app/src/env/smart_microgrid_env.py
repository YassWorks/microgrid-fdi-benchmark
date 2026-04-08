import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.env.components.battery import Battery
from app.src.env.components.generators import (
    chp_output,
    solar_production,
    wind_production,
)
from app.src.env.components.load import generate_load
from app.src.env.components.power_balance import compute_balance
from app.src.env.components.pricing import generate_price
from app.src.env.components.weather import generate_weather
from app.src.utils.noise import add_noise
from app.src.utils.logger import get_logger


logger = get_logger(__name__)


class SmartMicrogridEnv(gym.Env):
    def __init__(
        self,
        battery: Battery = Battery(),
        time: float = 0,
        solar_capacity: float = 100.0,
        wind_capacity: float = 50.0,
        chp_capacity: float = 30.0,
        grid_limit: float = 50.0,
    ):
        super().__init__()
        self.time = time
        self.battery = battery
        self.solar_capacity = solar_capacity
        self.wind_capacity = wind_capacity
        self.chp_capacity = chp_capacity
        self.grid_limit = grid_limit

        # Action space: [battery_action, action_grid, action_chp]
        # battery_action: -1 (discharge), 1 (charge)
        # action_grid: 0 (no import), 1 (import from grid) : How much to import from the grid, up to grid_limit
        # action_chp: 0 (off), 1 (on) : CHP production level is fixed when on
        self.action_space = spaces.Box(
            low=np.array([-1, 0, 0]), high=np.array([1, 1, 1]), dtype=np.float32
        )
        # Observation space: [time, battery_soc, solar_production, wind_production, chp_capacity, grid_limit, demand=1]
        # For simplicity, we assume demand is constant at 1 unit
        # time: 0 to 24 hours, battery_soc: 0 to 100%, solar/wind production: 0 to their respective capacities, chp_capacity: 0 or max, grid_limit: 0 to max
        self.observation_space = spaces.Box(
            low=0, high=100, shape=(7,), dtype=np.float32
        )
        logger.info(
            "SmartMicrogridEnv initialized with battery capacity: %s, solar capacity: %s, wind capacity: %s, CHP capacity: %s, grid limit: %s",
        )

    def reset(self, seed=None, options=None, reset_battery: Battery = Battery()):
        # Reset the environment to an initial state
        self.time = 0
        self.battery = reset_battery
        logger.debug(
            "Environment reset: time set to 0, battery state of charge reset to %s",
            self.battery.soc,
        )
        return self._get_obs(), {}

    def step(self, action):
        battery_a, grid_a, chp_a = action

        # update time
        self.time += 1

        # generate weather and load
        temp, cloud, wind_speed = generate_weather(self.time)
        load = generate_load(self.time)

        # calculate production (solar, wind)
        solar = solar_production(self.time, cloud, self.solar_capacity)
        wind = wind_production(wind_speed, self.wind_capacity)

        # Generate price at time=self.time
        price = generate_price(self.time)

        # Add noise to load observation to simulate sensor uncertainty
        load_obs = add_noise(load)

        # Calculate battery power, CHP output, and grid supply
        battery_power = self.battery.step(battery_a)
        chp = chp_output(chp_a, self.chp_capacity)
        supply = solar + wind + chp + max(0, battery_power)

        # Calculate deficit and grid import
        deficit = compute_balance(load_obs, supply)
        grid = min(deficit, self.grid_limit) * grid_a
        cost = grid * price

        reward = -cost  # Negative cost as reward
        if deficit > 0:
            reward -= deficit * 10  # Penalty for unmet demand

        done = self.time > 100  # Episode ends after 100 time steps

        logger.debug(
            "Step completed: time=%s, reward=%s, done=%s", self.time, reward, done
        )
        return self._get_obs(), reward, done, False, {}

    def _get_obs(self):
        return np.array(
            [
                self.time,
                self.battery.soc,
                self.solar_capacity,
                self.wind_capacity,
                self.chp_capacity,
                self.grid_limit,
                1,  # Assuming constant demand for simplicity
            ],
            dtype=np.float32,
        )
