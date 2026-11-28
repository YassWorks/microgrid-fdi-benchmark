import numpy as np

from app.src.attacks.base import BaseAttacker

# Sign of the error that makes the microgrid look better supplied than it is.
_OPTIMISTIC_SIGNS = {
    "power": -1.0,
    "available_power": 1.0,
    "soc": 1.0,
    "wind_speed": 1.0,
    "cloud_cover": -1.0,
    "price": -1.0,
}


class NoiseAttacker(BaseAttacker):
    """Independent uniform error on every reading, redrawn every hour."""

    def __init__(self, epsilon: float):
        super().__init__(epsilon)
        self._rng = np.random.default_rng()

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(None if seed is None else [seed, 1])

    def direction(self, true_vector: np.ndarray) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, size=len(self.codec.sensor_idx))


class BiasAttacker(BaseAttacker):
    """
    Constant full-budget bias on every reading.

    ``optimistic``: load reads low, generation and battery charge read high and
    the price reads low. ``pessimistic`` is the opposite.
    """

    def __init__(self, epsilon: float, mode: str = "optimistic"):
        super().__init__(epsilon)
        if mode not in ("optimistic", "pessimistic"):
            raise ValueError("mode must be 'optimistic' or 'pessimistic'")
        self._sign = 1.0 if mode == "optimistic" else -1.0

    def direction(self, true_vector: np.ndarray) -> np.ndarray:
        return self._sign * np.array(
            [_OPTIMISTIC_SIGNS[path[-1]] for path in self.codec.sensor_paths]
        )


class MixtureAttacker(BaseAttacker):
    """At every reset, pick one attacker from the pool at random, or none with probability ``clean_prob``."""

    def __init__(self, attackers: list[BaseAttacker], clean_prob: float = 0.2):
        super().__init__(epsilon=0.0)
        self._attackers = attackers
        self._clean_prob = float(clean_prob)
        self._active: BaseAttacker | None = None
        self._rng = np.random.default_rng()

    def bind(self, codec) -> None:
        super().bind(codec)
        for attacker in self._attackers:
            attacker.bind(codec)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng([seed, 2])
        if self._rng.random() < self._clean_prob:
            self._active = None
        else:
            self._active = self._attackers[self._rng.integers(len(self._attackers))]
            self._active.reset(seed)

    def direction(self, true_vector: np.ndarray) -> np.ndarray:
        return np.zeros(len(self.codec.sensor_idx))

    def perturb(self, true_vector: np.ndarray) -> np.ndarray:
        if self._active is None:
            return true_vector
        return self._active.perturb(true_vector)
