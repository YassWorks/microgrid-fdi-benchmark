import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.env.components.external.base import BaseExternalDataComponent
from app.src.env.components.external.pricing import MockPriceData
from app.src.env.components.external.weather import MockWeatherData
from app.src.env.components.generation.base import BaseGenerationComponent
from app.src.env.components.generation.chp import MockCHPProduction
from app.src.env.components.generation.solar import MockSolarProduction
from app.src.env.components.generation.wind import MockWindProduction
from app.src.env.components.load.base import BaseLoadComponent
from app.src.env.components.load.critical_load import MockCriticalLoadComponent
from app.src.env.components.storage.base import BaseESSComponent
from app.src.env.components.storage.battery import Battery, MockBattery
from app.src.env.helpers.noise import add_noise
from app.src.env.helpers.power_balance import compute_balance
from app.src.utils.logger import get_logger

logger = get_logger(__name__)


class MicrogridEnv(gym.Env):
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
        dt_hours: float = 1.0,
        episode_horizon: int = 100,
        max_load_kw: float = 120.0,
    ):
        super().__init__()

        if dt_hours <= 0:
            raise ValueError("dt_hours must be > 0")
        if episode_horizon <= 0:
            raise ValueError("episode_horizon must be > 0")

        self.time = float(time)
        self.dt_hours = float(dt_hours)
        self.episode_horizon = int(episode_horizon)
        self.max_load_kw = float(max_load_kw)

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

        self.solar_capacity = float(solar_capacity)
        self.wind_capacity = float(wind_capacity)
        self.chp_capacity = float(chp_capacity)
        self.grid_limit = float(grid_limit)

        # Action vector (kW):
        #   [0] battery_charge_request,  [1] battery_discharge_request,
        #   [2] grid_import_request,     [3] chp_dispatch_request.
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array(
                [
                    self.battery.max_charge_kw,
                    self.battery.max_discharge_kw,
                    self.grid_limit,
                    self.chp_capacity,
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

        max_balance = (
            self.solar_capacity
            + self.wind_capacity
            + self.chp_capacity
            + self.battery.max_discharge_kw
            + self.grid_limit
            + self.max_load_kw
            + self.battery.max_charge_kw
        )

        # Observation vector:

        self.observation_space = spaces.Box(
            low=np.array(
                [
                    0.0,            # time
                    0.0,            # soc_ratio
                    0.0,            # soc_kwh
                    0.0,            # load_kw
                    0.0,            # solar_kw
                    0.0,            # wind_kw
                    0.0,            # chp_kw
                    0.0,            # grid_kw
                    0.0,            # price
                    -40.0,          # temperature
                    0.0,            # cloud_cover
                    0.0,            # wind_speed
                    -max_balance,   # balance_kw
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    float(self.episode_horizon),
                    1.0,
                    self.battery.capacity_kwh,
                    self.max_load_kw,
                    self.solar_capacity,
                    self.wind_capacity,
                    self.chp_capacity,
                    self.grid_limit,
                    2.0,
                    60.0,
                    1.0,
                    30.0,
                    max_balance,
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

        logger.info(
            "SmartMicrogridEnv initialized with battery=%s, horizon=%s, dt_hours=%s",
            type(self.battery).__name__,
            self.episode_horizon,
            self.dt_hours,
        )

    @staticmethod
    def _invoke_component(
        component: object, method_names: tuple[str, ...], *args: float
    ) -> float:
        for method_name in method_names:
            method = getattr(component, method_name, None)
            if method is not None:
                return float(method(*args))
        available = ", ".join(method_names)
        raise AttributeError(
            f"{type(component).__name__} does not expose any of: {available}"
        )

    def _consume_load(self, time: float) -> float:
        if hasattr(self.critical_load, "generate_load"):
            return float(self.critical_load.generate_load(time))
        if hasattr(self.critical_load, "load_consume"):
            return float(self.critical_load.load_consume(time))
        raise AttributeError(
            f"{type(self.critical_load).__name__} does not expose load generation API"
        )

    def _build_obs(
        self,
        *,
        load_kw: float,
        solar_kw: float,
        wind_kw: float,
        chp_kw: float,
        grid_kw: float,
        price: float,
        temperature: float,
        cloud: float,
        wind_speed: float,
        balance_kw: float,
    ) -> np.ndarray:
        # Keep this order aligned with observation_space bounds above.
        return np.array(
            [
                self.time,
                self.battery.soc,
                self.battery.soc_kwh,
                load_kw,
                solar_kw,
                wind_kw,
                chp_kw,
                grid_kw,
                price,
                temperature,
                cloud,
                wind_speed,
                balance_kw,
            ],
            dtype=np.float32,
        )

    def reset(
        self,
        seed=None,
        options=None,
        reset_battery: Battery | MockBattery | None = None,
    ):
        super().reset(seed=seed)

        # Reset clock and optionally replace battery instance.
        self.time = 0
        if reset_battery is not None:
            self.battery = reset_battery

        # Build a baseline state at t=0 with no dispatch yet.
        temperature, cloud, wind_speed = self.weather_data.generate_weather(self.time)
        load_kw = self._consume_load(self.time)
        solar_kw = self._invoke_component(
            self.solar_producer,
            ("solar_generate", "solar_production"),
            self.time,
            cloud,
            self.solar_capacity,
        )
        wind_kw = self._invoke_component(
            self.wind_producer,
            ("wind_generate", "wind_production"),
            wind_speed,
            self.wind_capacity,
        )
        price = float(self.price_data.generate_price(self.time))
        balance_kw = compute_balance(solar_kw + wind_kw, load_kw)

        # At reset we report chp/grid as 0 because no control action has run.
        obs = self._build_obs(
            load_kw=load_kw,
            solar_kw=solar_kw,
            wind_kw=wind_kw,
            chp_kw=0.0,
            grid_kw=0.0,
            price=price,
            temperature=temperature,
            cloud=cloud,
            wind_speed=wind_speed,
            balance_kw=balance_kw,
        )

        logger.debug("Environment reset: time=%s, soc=%s", self.time, self.battery.soc)
        return obs, {}

    def step(self, action):
        # Temporary behavior: ignore provided action and sample from action_space.
        sampled_action = np.asarray(self.action_space.sample(), dtype=np.float32)
        charge_request_kw, discharge_request_kw, grid_request_kw, chp_request_kw = (
            float(x) for x in sampled_action
        )

        # Move the simulation forward by one timestep.
        self.time += 1

        # External signals and measured demand.
        temperature, cloud, wind_speed = self.weather_data.generate_weather(self.time)
        load_kw = add_noise(self._consume_load(self.time))

        # Renewable generation (not directly dispatchable here).
        solar_kw = self._invoke_component(
            self.solar_producer,
            ("solar_generate", "solar_production"),
            self.time,
            cloud,
            self.solar_capacity,
        )
        wind_kw = self._invoke_component(
            self.wind_producer,
            ("wind_generate", "wind_production"),
            wind_speed,
            self.wind_capacity,
        )

        # CHP component expects a normalized control in [0, 1].
        chp_control = 0.0
        if self.chp_capacity > 0:
            chp_control = np.clip(chp_request_kw / self.chp_capacity, 0.0, 1.0)
        chp_kw = self._invoke_component(
            self.chp_producer,
            ("chp_generate", "chp_output"),
            chp_control,
            self.chp_capacity,
        )

        # Battery returns actual feasible power after internal limits/SOC checks.
        charge_kw = float(
            self.battery.charge(charge_request_kw, dt_hours=self.dt_hours)
        )
        discharge_kw = float(
            self.battery.discharge(discharge_request_kw, dt_hours=self.dt_hours)
        )

        # Power balance before grid, then apply bounded grid import.
        generation_kw = solar_kw + wind_kw + chp_kw + discharge_kw
        demand_kw = load_kw + charge_kw
        pre_grid_balance_kw = compute_balance(generation_kw, demand_kw)
        grid_needed_kw = max(-pre_grid_balance_kw, 0.0)
        grid_kw = min(grid_request_kw, self.grid_limit, grid_needed_kw)
        balance_kw = compute_balance(generation_kw + grid_kw, demand_kw)

        # Simple reward: cheaper and more balanced operation is better.
        price = float(self.price_data.generate_price(self.time))
        grid_cost = grid_kw * price * self.dt_hours
        imbalance_penalty = abs(balance_kw) * 2.0
        battery_usage_penalty = (charge_kw + discharge_kw) * 0.02
        reward = -(grid_cost + imbalance_penalty + battery_usage_penalty)

        # End episode at configured horizon.
        done = self.time >= self.episode_horizon

        obs = self._build_obs(
            load_kw=load_kw,
            solar_kw=solar_kw,
            wind_kw=wind_kw,
            chp_kw=chp_kw,
            grid_kw=grid_kw,
            price=price,
            temperature=temperature,
            cloud=cloud,
            wind_speed=wind_speed,
            balance_kw=balance_kw,
        )

        # Keep both sampled and input actions for debugging/tracing.
        info = {
            "used_sampled_action": True,
            "sampled_action": sampled_action,
            "input_action": None if action is None else np.asarray(action),
            "charge_kw": charge_kw,
            "discharge_kw": discharge_kw,
            "grid_cost": float(grid_cost),
            "imbalance_penalty": float(imbalance_penalty),
        }

        logger.debug(
            "Step completed: time=%s, reward=%s, done=%s", self.time, reward, done
        )
        return obs, float(reward), bool(done), False, info
