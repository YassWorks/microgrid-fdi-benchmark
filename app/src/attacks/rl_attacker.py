from pathlib import Path

import numpy as np

from app.src.attacks.base import BaseAttacker
from app.src.rl.policy import SavedPolicy


class RLAttacker(BaseAttacker):
    """Attacker that picks the error on every reading with a trained SAC policy."""

    def __init__(self, epsilon: float, model_path: str | Path):
        super().__init__(epsilon)
        self._policy = SavedPolicy(model_path)

    def direction(self, true_vector: np.ndarray) -> np.ndarray:
        return self._policy.predict(true_vector)
