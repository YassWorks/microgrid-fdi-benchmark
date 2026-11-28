from abc import ABC, abstractmethod

import numpy as np

from app.src.env.obs_codec import ObsCodec


class BaseAttacker(ABC):
    """
    False data injection on the EMS observation.

    Every sensor reading ``r`` is replaced by ``r * (1 + epsilon * a)`` with
    ``a`` in [-1, 1], then clipped to the sensor's range. ``epsilon`` is the
    attack budget: the largest relative error the attacker can inject into any
    single reading. The clock is never changed.
    """

    def __init__(self, epsilon: float):
        if epsilon < 0:
            raise ValueError("epsilon must be >= 0")
        self.epsilon = float(epsilon)
        self.codec: ObsCodec | None = None

    def bind(self, codec: ObsCodec) -> None:
        self.codec = codec

    def reset(self, seed: int | None = None) -> None:
        return None

    @abstractmethod
    def direction(self, true_vector: np.ndarray) -> np.ndarray:
        """Return ``a``: one value in [-1, 1] per sensor reading, in ``codec.sensor_paths`` order."""

    def perturb(self, true_vector: np.ndarray) -> np.ndarray:
        idx = self.codec.sensor_idx
        direction = np.clip(self.direction(true_vector), -1.0, 1.0)
        attacked = true_vector.copy()
        attacked[idx] = np.clip(
            true_vector[idx] * (1.0 + self.epsilon * direction),
            self.codec.low[idx],
            self.codec.high[idx],
        )
        return attacked
