import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC


class SavedPolicy:
    """
    A trained SAC policy with its observation normalisation statistics.

    ``path`` is the model path without extension: ``<path>.zip`` holds the SAC
    model and ``<path>_vecnormalize.pkl`` the VecNormalize statistics.
    """

    def __init__(self, path: str | Path):
        path = Path(path)
        model_file = path.with_name(path.name + ".zip")
        stats_file = path.with_name(path.name + "_vecnormalize.pkl")
        for file in (model_file, stats_file):
            if not file.exists():
                raise FileNotFoundError(
                    f"Missing policy file: {file}. Trained models are not in git: "
                    "download the release asset (docs/reproduce.md) or train the model."
                )

        self.model = SAC.load(str(model_file), device="cpu")
        with open(stats_file, "rb") as f:
            self._normalizer = pickle.load(f)
        self._normalizer.training = False

    def predict(self, vector: np.ndarray) -> np.ndarray:
        """Deterministic action for one flat observation vector."""
        normalized = self._normalizer.normalize_obs(vector.reshape(1, -1))
        action, _ = self.model.predict(normalized, deterministic=True)
        return action.reshape(-1)
