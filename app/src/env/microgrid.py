import gymnasium as gym
import numpy as np
from gymnasium import spaces


from app.src.env.components.load.base import BaseLoadComponent
from app.src.env.components.storage.base import BaseESSComponent
from app.src.env.components.external.base import BaseExternalDataComponent
from app.src.env.components.generation.base import BaseGenerationComponent


from app.src.env.components.external.pricing import MockPriceData
from app.src.env.components.external.weather import MockWeatherData
from app.src.env.components.generation.chp import MockCHPProduction
from app.src.env.components.generation.solar import MockSolarProduction
from app.src.env.components.generation.wind import MockWindProduction
from app.src.env.components.load.critical_load import (
    MockCriticalLoadComponent,
)


from app.src.env.components.storage.battery import Battery, MockBattery
from app.src.env.helpers.noise import add_noise
from app.src.env.helpers.power_balance import compute_balance
from app.src.utils.logger import get_logger


logger = get_logger(__name__)


class SmartMicrogridEnv(gym.Env):
    def __init__(
        self,
        #
        #
        # components
        battery: BaseESSComponent | None = None,
        weather_data: BaseExternalDataComponent | None = None,
        price_data: BaseExternalDataComponent | None = None,
        load: BaseLoadComponent | None = None,
        solar_producer: BaseGenerationComponent | None = None,
        wind_producer: BaseGenerationComponent | None = None,
        chp_producer: BaseGenerationComponent | None = None,
        #
        #
        # parameters
        time: float = 0,
        solar_capacity: float = 100.0,
        wind_capacity: float = 50.0,
        chp_capacity: float = 30.0,
        grid_limit: float = 50.0,
        # balance: float = 1000 # (in $)
    ):
        super().__init__()
        self.time = time
        self.battery = battery if battery is not None else MockBattery()
        self.weather_data = (
            weather_data if weather_data is not None else MockWeatherData()
        )
        self.price_data = price_data if price_data is not None else MockPriceData()
        self.critical_load = load if load is not None else MockCriticalLoadComponent()
        self.solar_producer = (
            solar_producer if solar_producer is not None else MockSolarProduction()
        )
        self.wind_producer = (
            wind_producer if wind_producer is not None else MockWindProduction()
        )
        self.chp_producer = (
            chp_producer if chp_producer is not None else MockCHPProduction()
        )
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
            "SmartMicrogridEnv initialized with battery=%s, solar_capacity=%s, wind_capacity=%s, chp_capacity=%s, grid_limit=%s",
            type(self.battery).__name__,
            self.solar_capacity,
            self.wind_capacity,
            self.chp_capacity,
            self.grid_limit,
        )

    @staticmethod
    def _invoke_generation(component, method_name: str, *args: float) -> float:
        method = getattr(component, method_name)

        # Some migrated components still declare methods without `self`.
        try:
            return float(method(*args))
        except TypeError:
            return float(getattr(type(component), method_name)(*args))

    def reset(
        self,
        seed=None,
        options=None,
        reset_battery: Battery | MockBattery | None = None,
    ):
        super().reset(seed=seed)

        # Reset the environment to an initial state
        self.time = 0
        if reset_battery is not None:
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
        _, cloud, wind_speed = self.weather_data.generate_weather(self.time)
        load = self.critical_load.generate_load(self.time)

        # calculate production (solar, wind)
        solar = self._invoke_generation(
            self.solar_producer,
            "solar_production",
            self.time,
            cloud,
            self.solar_capacity,
        )
        wind = self._invoke_generation(
            self.wind_producer,
            "wind_production",
            wind_speed,
            self.wind_capacity,
        )

        # Generate price at time=self.time
        price = self.price_data.generate_price(self.time)

        # Add noise to load observation to simulate sensor uncertainty
        load_obs = add_noise(load)

        # Calculate battery power, CHP output, and grid supply
        battery_power = float(self.battery.step(battery_a))
        chp = self._invoke_generation(
            self.chp_producer, "chp_output", chp_a, self.chp_capacity
        )
        supply = solar + wind + chp + max(0.0, battery_power)

        # Calculate deficit and grid import
        deficit = compute_balance(load_obs, supply)
        grid = min(max(deficit, 0.0), self.grid_limit) * float(
            np.clip(grid_a, 0.0, 1.0)
        )
        cost = grid * price

        reward = -cost  # Negative cost as reward
        if deficit > 0:
            reward -= deficit * 10  # Penalty for unmet demand

        done = self.time > 100  # Episode ends after 100 time steps

        logger.debug(
            "Step completed: time=%s, reward=%s, done=%s", self.time, reward, done
        )
        return self._get_obs(), float(reward), bool(done), False, {}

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
