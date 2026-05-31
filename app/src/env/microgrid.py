import gymnasium as gym
import numpy as np
from gymnasium import spaces
from collections import deque

from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.rendering.renderer import MicrogridRenderer
from app.src.utils.logger import get_logger

logger = get_logger(__name__)


class MicrogridEnv(gym.Env):
    """
    Custom Gym environment for microgrid management.

    Action space:
        Dict of component-level setpoints. Each controllable device gets
        its own key. The EMS decides power setpoints. System enforces
        power balance, curtailment, and blackout.

    Observation space:
        Dict with global state + per-component observations.
        Includes ``price`` as a top-level scalar for direct economic
        signal access, plus ``weather`` data and ``available_power`` for
        renewables so the EMS knows how much is being curtailed.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        system: MicrogridSystem,
        obs_history: int = 3,
        episode_horizon: int = 100,
        max_import_kw: float = 100.0,
        max_export_kw: float = 100.0,
        initial_balance: float = 1000.0,
        render_mode: str | None = None,
    ):
        super().__init__()

        self.system = system
        self.obs_history = max(1, int(obs_history))
        self.episode_horizon = episode_horizon
        self.max_import_kw = max_import_kw
        self.max_export_kw = max_export_kw
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.np_random = np.random.default_rng()
        self.time = 0
        self.render_mode = render_mode
        self.renderer = None
        self._last_action: dict = {}
        self._last_output: dict = {}
        self._last_reward: float = 0.0
        # history buffers (most recent at the right end)
        self._action_history: deque = deque(maxlen=self.obs_history)
        self._reward_history: deque = deque(maxlen=self.obs_history)

        self.action_space = self._build_action_space()
        self.observation_space = self._build_observation_space()

        logger.info(
            f"Initialized MicrogridEnv with horizon={episode_horizon}, "
            f"max_import={max_import_kw}, max_export={max_export_kw}, "
            f"initial_balance={initial_balance}, render_mode={render_mode}"
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.np_random = self._np_random

        self.time = 0
        self.balance = self.initial_balance
        self._last_action = {}
        self._last_output = {}
        self._last_reward = 0.0
        self._action_history.clear()
        self._reward_history.clear()

        ctx = self._build_step_context()
        self.system.reset(ctx)

        if self.renderer is not None:
            self.renderer.reset_episode()
            self.render()

        raw_obs = self.system.get_raw_obs(ctx)
        return self._build_observation(raw_obs), {}

    def step(self, action):
        self.time += 1
        ctx = self._build_step_context()

        out = self.system.step(ctx, action)

        base_reward = float(out["reward"])
        reward = base_reward
        variation_penalty = self._action_variation_penalty(action, self._last_action)
        reward -= variation_penalty
        truncated = self.time >= self.episode_horizon
        terminated, termination_penalty = self._termination_from_limits(out)

        self.balance += out["grid_financial_delta"]
        reward -= termination_penalty
        out["reward_components"] = {
            "base_reward": base_reward,
            "action_variation_penalty": variation_penalty,
            "termination_penalty": termination_penalty,
        }
        out["action_variation_penalty"] = variation_penalty
        out["termination_penalty"] = termination_penalty
        out["reward"] = reward
        # push to history buffers
        self._action_history.append(action if isinstance(action, dict) else {})
        self._reward_history.append(reward)
        self._last_action = action
        self._last_reward = reward

        obs = self._build_observation(out["observation"])

        # Store for renderer
        self._last_output = out

        if self.render_mode is not None:
            self.render(terminated=terminated)

        logger.debug(f"Step {self.time}: Reward={reward}, Done={terminated}")

        return obs, reward, terminated, truncated, out

    def render(self, terminated: bool = False):
        if self.render_mode is None:
            return None
        if self.renderer is None:
            self.renderer = MicrogridRenderer(self.system.components, self.render_mode)
        self.renderer.update(self._last_action, self._last_output, self.time, self.balance, terminated)
        self.renderer.process_events()
        frame = self.renderer.render()
        self.renderer.sleep()
        return frame

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _build_action_space(self) -> spaces.Dict:
        """
        Build the action space: one setpoint per controllable device.

        * Generation: ``intensity`` in [0, 1]  (fraction of available power)
        * Storage:    ``p_set`` in [-max_charge, +max_discharge]
                      (positive = discharge, negative = charge)
        * Grid:       ``p_set`` in [-max_export, +max_import]
                      (positive = import / buy, negative = export / sell)
        """
        action_dict: dict[str, spaces.Space] = {}

        for name, comp in self.system.components.items():
            if comp.type == "generation":
                action_dict[name] = spaces.Dict(
                    {"intensity": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)}
                )
            elif comp.type == "storage":
                max_charge = float(comp.max_charge_kw)
                max_discharge = float(comp.max_discharge_kw)
                action_dict[name] = spaces.Dict(
                    {
                        "p_set": spaces.Box(
                            -max_charge,
                            max_discharge,
                            shape=(1,),
                            dtype=np.float32,
                        )
                    }
                )

        action_dict["grid"] = spaces.Dict(
            {
                "p_set": spaces.Box(
                    -self.max_export_kw,
                    self.max_import_kw,
                    shape=(1,),
                    dtype=np.float32,
                )
            }
        )

        return spaces.Dict(action_dict)

    def _build_observation_space(self) -> spaces.Dict:
        """
        Build the observation space.

        Global keys (top-level):
            * time_of_day_sin / cos
            * balance
            * max_import_kw / max_export_kw

        Per-component keys:
            * Declared via ``comp.observation_spec`` on each class.
            * Renewable generators expose ``available_power`` so the EMS
              knows the headroom for curtailment decisions.
        """
        obs_dict: dict[str, spaces.Space] = {
            "time_of_day_sin": spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
            "time_of_day_cos": spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
            "episode_progress": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "balance": spaces.Box(-1e6, 1e6, shape=(1,), dtype=np.float32),
            "reward_history": spaces.Box(-1e6, 1e6, shape=(self.obs_history,), dtype=np.float32),
            "max_import_kw": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
            "max_export_kw": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
            "action_history": self._build_action_history_space(self.action_space, self.obs_history),
        }

        for name, comp in self.system.components.items():
            spec = comp.observation_spec
            obs_dict[name] = spaces.Dict(
                {
                    key: spaces.Box(low, high, shape=(1,), dtype=np.float32)
                    for key, (low, high) in spec.items()
                }
            )

        return spaces.Dict(obs_dict)

    # --- Helpers

    def _build_observation(self, raw_obs: dict) -> dict:
        """
        Convert the raw system observation into a Gymnasium-compatible dict.
        This is what will get fed to the EMS.
        """
        hour = self.time % 24
        obs: dict[str, np.ndarray | dict] = {
            "time_of_day_sin": np.array(
                [np.sin(2 * np.pi * hour / 24)], dtype=np.float32
            ),
            "time_of_day_cos": np.array(
                [np.cos(2 * np.pi * hour / 24)], dtype=np.float32
            ),
            "episode_progress": np.array(
                [min(self.time / max(self.episode_horizon, 1), 1.0)], dtype=np.float32
            ),
            # normalize balance by initial_balance to keep scale comparable
            "balance": np.array(
                [self.balance / max(self.initial_balance, 1.0)], dtype=np.float32
            ),
            "reward_history": np.asarray(
                list(self._reward_history) + [0.0] * max(0, self.obs_history - len(self._reward_history)),
                dtype=np.float32,
            ),
            "max_import_kw": np.array([self.max_import_kw], dtype=np.float32),
            "max_export_kw": np.array([self.max_export_kw], dtype=np.float32),
            "action_history": self._build_action_history_obs_list(
                list(self._action_history), self.action_space, self.obs_history
            ),
        }

        for name, space in self.observation_space.spaces.items():
            if name in obs:
                continue  # already handled above

            comp_obs = raw_obs[name]
            if isinstance(space, spaces.Dict):
                obs[name] = {
                    key: np.array(
                        [float(comp_obs[key])],
                        dtype=np.float32,
                    )
                    for key in space.spaces
                }

        return obs

    def _build_action_history_space(self, space: spaces.Space, length: int) -> spaces.Space:
        """Return a space describing a history of `length` actions matching `space`.

        For Boxes the returned Box has leading dimension `length`.
        For Dicts the function recurses.
        """
        if isinstance(space, spaces.Dict):
            return spaces.Dict(
                {
                    key: self._build_action_history_space(subspace, length)
                    for key, subspace in space.spaces.items()
                }
            )
        if isinstance(space, spaces.Box):
            low = np.asarray(space.low, dtype=np.float32)
            high = np.asarray(space.high, dtype=np.float32)
            new_shape = (length,) + space.shape
            low_rep = np.repeat(low.reshape((1,) + space.shape), length, axis=0)
            high_rep = np.repeat(high.reshape((1,) + space.shape), length, axis=0)
            return spaces.Box(low=low_rep, high=high_rep, shape=new_shape, dtype=np.float32)
        raise TypeError(f"Unsupported action space type: {type(space)}")

    def _build_action_history_obs_list(self, values: list, space: spaces.Space, length: int):
        """Construct an observation object representing the last `length` actions.

        `values` is a list of action dicts (most recent last). Missing entries are zero-filled.
        """
        # pad to length with empty dicts
        pad = [None] * max(0, length - len(values))
        seq = pad + values[-length:]

        if isinstance(space, spaces.Dict):
            return {
                key: self._build_action_history_obs_list([v.get(key) if v else None for v in seq], subspace, length)
                for key, subspace in space.spaces.items()
            }

        if isinstance(space, spaces.Box):
            # build array shape (length, *space.shape)
            arrs = []
            for v in seq:
                if v is None:
                    arrs.append(np.zeros(space.shape, dtype=np.float32))
                else:
                    arr = np.asarray(v, dtype=np.float32).reshape(space.shape)
                    arrs.append(arr.astype(np.float32))
            return np.stack(arrs, axis=0)

        raise TypeError(f"Unsupported action space type: {type(space)}")

    def _build_step_context(self) -> dict:
        return {"time": self.time, "rng": self.np_random, "dt_hours": 1.0}

    def _termination_from_limits(self, out: dict) -> tuple[bool, float]:
        """
        Check hard operational limits.

        * Blackout: supply < demand
        * Bankruptcy: balance would go negative
        """
        blackout = float(out["blackout"])
        if blackout > 0:
            blackout_penalty = float(
                self.system.penalties.get("blackout_penalty_per_kwh", 100.0)
            )
            return True, abs(blackout) * blackout_penalty

        projected_balance = self.balance + out["grid_financial_delta"]
        if projected_balance < 0:
            bankruptcy_penalty = float(
                self.system.penalties.get("bankruptcy_penalty_per_kwh", 10.0)
            )
            return True, abs(projected_balance) * bankruptcy_penalty

        return False, 0.0

    def _action_variation_penalty(self, action: dict, previous_action: dict) -> float:
        variation_rate = float(
            self.system.penalties.get("action_variation_penalty_per_unit", 0.0)
        )
        if variation_rate <= 0.0:
            return 0.0
        if not previous_action:
            return 0.0

        current_vec, bounds_vec = self._flatten_action(action)
        previous_vec, previous_bounds = self._flatten_action(previous_action)
        if current_vec.size == 0 or previous_vec.size == 0:
            return 0.0
        if current_vec.shape != previous_vec.shape or bounds_vec.shape != previous_bounds.shape:
            return 0.0

        scale = np.maximum(bounds_vec, 1e-6)
        normalized_delta = np.abs(current_vec - previous_vec) / scale
        return variation_rate * float(np.mean(normalized_delta))

    def _flatten_action(self, action: dict) -> tuple[np.ndarray, np.ndarray]:
        values: list[float] = []
        bounds: list[float] = []

        def recurse(space: spaces.Space, value):
            if isinstance(space, spaces.Dict) and isinstance(value, dict):
                for key in sorted(space.spaces.keys()):
                    if key not in value:
                        continue
                    recurse(space.spaces[key], value[key])
                return

            if isinstance(space, spaces.Box):
                arr = np.asarray(value, dtype=np.float32).reshape(-1)
                span = np.asarray(space.high - space.low, dtype=np.float32).reshape(-1)
                values.extend(arr.tolist())
                bounds.extend(span.tolist())

        recurse(self.action_space, action)
        return np.asarray(values, dtype=np.float32), np.asarray(bounds, dtype=np.float32)
