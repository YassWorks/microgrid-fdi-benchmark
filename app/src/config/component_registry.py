from pathlib import Path

import yaml

from app.src.attacks.noise import NoiseAttacker
from app.src.attacks.rl_attacker import RLAttacker
from app.src.env.components.ems.deterministic_ems import DeterministicEMS
from app.src.env.components.ems.rl_ems import RLEMS
from app.src.env.components.external.pricing import PriceData
from app.src.env.components.external.weather import WeatherData
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.generation.wind import WindProduction
from app.src.env.components.load.load import LoadComponent
from app.src.env.components.storage.battery import Battery

DEFAULT_CONFIG_PATH = Path(__file__).parent / "components.yml"


def load_config(path: Path | None = None) -> dict:
    path = path or DEFAULT_CONFIG_PATH
    with open(path) as f:
        return yaml.safe_load(f)


COMPONENT_REGISTRY = {
    "solar": SolarProduction,
    "wind": WindProduction,
    "battery": Battery,
    "load": LoadComponent,
    "price": PriceData,
    "weather": WeatherData,
}

COMPONENT_TYPE_MAP = {
    "solar": "generation",
    "wind": "generation",
    "battery": "storage",
    "load": "load",
    "price": "external",
    "weather": "external",
}

EMS_REGISTRY = {
    "deterministic": DeterministicEMS,
    "rl": RLEMS,
}

ATTACKER_REGISTRY: dict[str, type] = {
    "noise": NoiseAttacker,
    "rl": RLAttacker,
}
