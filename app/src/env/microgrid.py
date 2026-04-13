import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.env.components.ems.base import BaseEMSComponent
from app.src.env.components.external.base import (
    BasePriceDataComponent,
    BaseWeatherDataComponent,
)
from app.src.env.components.load.base import BaseLoadComponent
from app.src.env.components.grid.base import BaseMainGridComponent
from app.src.env.components.generation.base import (
    BaseCHPGenerationComponent,
    BaseSolarGenerationComponent,
    BaseWindGenerationComponent,
)
from app.src.env.components.storage.base import BaseESSComponent

from app.src.env.components.external.pricing import MockPriceData
from app.src.env.components.grid.state_grid import MockStateGrid
from app.src.env.components.external.weather import MockWeatherData
from app.src.env.components.generation.chp import MockCHPProduction
from app.src.env.components.generation.solar import MockSolarProduction
from app.src.env.components.generation.wind import MockWindProduction
from app.src.env.components.load.critical_load import MockCriticalLoadComponent
from app.src.env.components.storage.battery import MockBattery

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
        ems: BaseEMSComponent | None = None,
        price_data: BasePriceDataComponent | None = None,
        weather_data: BaseWeatherDataComponent | None = None,
        chp_producer: BaseCHPGenerationComponent | None = None,
        solar_producer: BaseSolarGenerationComponent | None = None,
        wind_producer: BaseWindGenerationComponent | None = None,
        grid: BaseMainGridComponent | None = None,
        battery: BaseESSComponent | None = None,
        load: BaseLoadComponent | None = None,
        #
        #
        # parameters
        time: float = 0,
        dt_hours: float = 1.0,
        episode_horizon: int = 100,
        #
        #
        # limits
        solar_capacity_kw: float = 100.0,
        wind_capacity_kw: float = 50.0,
        chp_capacity_kw: float = 30.0,
        grid_limit_kw: float = 50.0,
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

        self.ems = ems
        self.price_data = price_data or MockPriceData()
        self.weather_data = weather_data or MockWeatherData()
        self.chp_producer = chp_producer or MockCHPProduction()
        self.solar_producer = solar_producer or MockSolarProduction()
        self.wind_producer = wind_producer or MockWindProduction()
        self.grid = (
            grid or MockStateGrid()
        )  # <--------------- currently unused, but can be integrated for more complex grid behavior
        self.battery = battery or MockBattery()
        self.critical_load = load or MockCriticalLoadComponent()
        self._initial_battery_soc = float(self.battery.soc)

        self.solar_capacity_kw = float(solar_capacity_kw)
        self.wind_capacity_kw = float(wind_capacity_kw)
        self.chp_capacity_kw = float(chp_capacity_kw)
        self.grid_limit_kw = float(grid_limit_kw)

        # ==============================================================
        # Action vector (normalized control in [0, 1]):
        #   [0] battery_charge_request,  [1] battery_discharge_request,
        #   [2] grid_import_request,     [3] chp_dispatch_request.
        # ==============================================================

        self.action_space = spaces.Box(
            low=np.zeros(4, dtype=np.float32),
            high=np.ones(4, dtype=np.float32),
            dtype=np.float32,
        )

        # ==============================================================
        # Observation vector:
        # ==============================================================

        max_power_balance = (
            self.solar_capacity_kw
            + self.wind_capacity_kw
            + self.chp_capacity_kw
            + self.battery.max_discharge_kw
            + self.grid_limit_kw
        )

        self.observation_space = spaces.Box(
            low=np.array(
                [
                    0.0,  # -------------------time
                    0.0,  # -------------------soc_ratio
                    0.0,  # -------------------soc_kwh
                    0.0,  # -------------------load_kw
                    0.0,  # -------------------solar_kw
                    0.0,  # -------------------wind_kw
                    0.0,  # -------------------chp_kw
                    0.0,  # -------------------grid_kw
                    0.0,  # -------------------price
                    -40.0,  # -----------------temperature
                    0.0,  # -------------------cloud_cover
                    0.0,  # -------------------wind_speed
                    -max_power_balance,  # ----balance_kw
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    float(self.episode_horizon),  # ------------time
                    1.0,  # ------------------------------------soc_ratio
                    self.battery.capacity_kwh,  # --------------soc_kwh
                    self.max_load_kw,  # -----------------------load_kw
                    self.solar_capacity_kw,  # -----------------solar_kw
                    self.wind_capacity_kw,  # ------------------wind_kw
                    self.chp_capacity_kw,  # -------------------chp_kw
                    self.grid_limit_kw,  # ---------------------grid_kw
                    2.0,  # ------------------------------------price
                    60.0,  # -----------------------------------temperature
                    1.0,  # ------------------------------------cloud_cover
                    30.0,  # -----------------------------------wind_speed
                    max_power_balance,  # ----------------------balance_kw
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

        # Same order as observation_space above.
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
        reset_battery: BaseESSComponent | None = None,
    ):
        """Resets the environment to an initial state and returns an initial observation."""
        super().reset(seed=seed)

        # 1. Reset clock and optionally replace battery instance.
        # 2. Build a baseline state at t=0 with no dispatch yet.
        # 3. At reset we report chp/grid as 0 because no control action has run.

        self.time = 0
        if reset_battery is not None:
            self.battery = reset_battery
            self._initial_battery_soc = float(self.battery.soc)
        else:
            self.battery.soc = self._initial_battery_soc

        temperature, cloud, wind_speed = self.weather_data.generate_weather(
            self.time, rng=self.np_random
        )
        load_kw = self.critical_load.load_consume(self.time, rng=self.np_random)
        solar_kw = self.solar_producer.solar_generate(
            time=self.time,
            cloud=cloud,
            capacity_kw=self.solar_capacity_kw,
            rng=self.np_random,
        )
        wind_kw = self.wind_producer.wind_generate(
            wind_speed=wind_speed,
            capacity_kw=self.wind_capacity_kw,
            rng=self.np_random,
        )

        price = float(self.price_data.generate_price(self.time, rng=self.np_random))
        balance_kw = compute_balance(solar_kw + wind_kw, load_kw)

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
        """Run one timestep of the environment's dynamics. Returns observation, reward, done, truncated, info."""

        self.time += 1

        # ==============================================================
        # Take action

        sampled_action = self.np_random.uniform(
            low=self.action_space.low,
            high=self.action_space.high,
        ).astype(np.float32)

        action_scale_kw = np.array(
            [
                self.battery.max_charge_kw,
                self.battery.max_discharge_kw,
                self.grid_limit_kw,
                self.chp_capacity_kw,
            ],
            dtype=np.float32,
        )
        sampled_action_kw = sampled_action * action_scale_kw

        charge_request_kw, discharge_request_kw, grid_request_kw, chp_request_kw = (
            float(x) for x in sampled_action_kw
        )
        # ==============================================================

        # ==============================================================
        # Progress environment state

        temperature, cloud, wind_speed = self.weather_data.generate_weather(
            self.time, rng=self.np_random
        )

        load_kw = add_noise(
            self.critical_load.load_consume(self.time, rng=self.np_random),
            rng=self.np_random,
        )

        solar_kw = self.solar_producer.solar_generate(
            time=self.time,
            cloud=cloud,
            capacity_kw=self.solar_capacity_kw,
            rng=self.np_random,
        )
        wind_kw = self.wind_producer.wind_generate(
            wind_speed=wind_speed,
            capacity_kw=self.wind_capacity_kw,
            rng=self.np_random,
        )

        # CHP component expects a normalized control in [0, 1].
        chp_control = np.clip(chp_request_kw / self.chp_capacity_kw, 0.0, 1.0)
        chp_kw = self.chp_producer.chp_generate(
            action=chp_control,
            capacity_kw=self.chp_capacity_kw,
            rng=self.np_random,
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

        grid_kw = min(grid_request_kw, self.grid_limit_kw, grid_needed_kw)
        balance_kw = compute_balance(generation_kw + grid_kw, demand_kw)
        # ==============================================================

        # ==============================================================
        # Compute reward

        # Simple reward: cheaper and more balanced operation is better.
        price = float(self.price_data.generate_price(self.time, rng=self.np_random))
        grid_cost = grid_kw * price * self.dt_hours

        imbalance_penalty = abs(balance_kw) * 2.0

        battery_usage_penalty = (charge_kw + discharge_kw) * 0.02

        reward = -(grid_cost + imbalance_penalty + battery_usage_penalty)
        # ==============================================================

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
            "sampled_action_kw": sampled_action_kw,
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
