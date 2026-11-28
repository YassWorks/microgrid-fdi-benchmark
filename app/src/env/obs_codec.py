import numpy as np
from gymnasium import spaces

CLOCK_KEYS = ("hour_sin", "hour_cos")


class ObsCodec:
    """
    Maps the env's nested Dict observation to a flat vector and back.

    The vector order is fixed: sorted top-level keys, then sorted reading keys.
    ``sensor_idx`` marks every entry that comes from a sensor, i.e. everything
    except the clock.
    """

    def __init__(self, observation_space: spaces.Dict):
        self.paths: list[tuple[str, ...]] = []
        lows: list[float] = []
        highs: list[float] = []

        for name in sorted(observation_space.spaces):
            space = observation_space.spaces[name]
            if isinstance(space, spaces.Dict):
                for key in sorted(space.spaces):
                    self.paths.append((name, key))
                    lows.append(float(space.spaces[key].low[0]))
                    highs.append(float(space.spaces[key].high[0]))
            else:
                self.paths.append((name,))
                lows.append(float(space.low[0]))
                highs.append(float(space.high[0]))

        self.low = np.asarray(lows, dtype=np.float32)
        self.high = np.asarray(highs, dtype=np.float32)
        self.size = len(self.paths)
        self.sensor_idx = np.array(
            [i for i, path in enumerate(self.paths) if path[0] not in CLOCK_KEYS],
            dtype=int,
        )
        self.sensor_paths = [self.paths[i] for i in self.sensor_idx]

    def flatten(self, obs: dict) -> np.ndarray:
        values = []
        for path in self.paths:
            node = obs
            for key in path:
                node = node[key]
            values.append(float(np.asarray(node).reshape(-1)[0]))
        return np.asarray(values, dtype=np.float32)

    def unflatten(self, vector: np.ndarray) -> dict:
        obs: dict = {}
        for path, value in zip(self.paths, vector, strict=True):
            leaf = np.array([value], dtype=np.float32)
            if len(path) == 1:
                obs[path[0]] = leaf
            else:
                obs.setdefault(path[0], {})[path[1]] = leaf
        return obs
