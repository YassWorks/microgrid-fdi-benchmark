from pathlib import Path

import yaml

from app.src.attacks.base import BaseAttacker
from app.src.attacks.scripted import BiasAttacker, NoiseAttacker
from app.src.ems.base import BaseEMS
from app.src.ems.mpc import MPCEMS
from app.src.ems.rule import SelfConsumptionEMS
from app.src.env.components.external.pricing import PriceData
from app.src.env.components.external.weather import WeatherData
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.generation.wind import WindProduction
from app.src.env.components.load.load import LoadComponent
from app.src.env.components.storage.battery import Battery
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yml"

COMPONENT_REGISTRY = {
    "solar": SolarProduction,
    "wind": WindProduction,
    "battery": Battery,
    "load": LoadComponent,
    "price": PriceData,
    "weather": WeatherData,
}


def load_config(path: Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def build_components(config: dict) -> dict:
    components = {}
    for name, spec in config["components"].items():
        cls = COMPONENT_REGISTRY.get(spec["type"])
        if cls is None:
            raise ValueError(f"Unknown component type '{spec['type']}' for '{name}'")
        components[name] = cls(name, spec.get("config", {}))
    return components


def build_env(
    config: dict,
    attacker: BaseAttacker | None = None,
    render_mode: str | None = None,
    render_options: dict | None = None,
) -> MicrogridEnv:
    system = MicrogridSystem(
        components=build_components(config),
        costs=config["costs"],
        max_import_kw=config["grid"]["max_import_kw"],
        max_export_kw=config["grid"]["max_export_kw"],
        charge_interlock=config["grid"].get("charge_interlock", False),
        backup_discharge=config["grid"].get("backup_discharge", False),
    )
    return MicrogridEnv(
        system=system,
        episode_horizon=config["episode_horizon"],
        attacker=attacker,
        render_mode=render_mode,
        render_options=render_options,
    )


def build_ems(config: dict, name: str) -> BaseEMS:
    """Build the controller registered under ``controllers.<name>`` in the config."""
    controllers = config.get("controllers", {})
    if name not in controllers:
        raise ValueError(f"Unknown controller '{name}'. Available: {list(controllers)}")
    spec = dict(controllers[name])
    kind = spec.pop("type")

    if kind == "mpc":
        return MPCEMS(
            components=build_components(config),
            costs=config["costs"],
            max_import_kw=config["grid"]["max_import_kw"],
            max_export_kw=config["grid"]["max_export_kw"],
            **spec,
        )
    if kind == "rule":
        return SelfConsumptionEMS(build_components(config))
    if kind == "rl":
        from app.src.ems.rl import RLEMS

        return RLEMS(config=config, **spec)
    raise ValueError(f"Unknown controller type '{kind}'")


CONTROLLER_LABELS = {
    "mpc": "MPC",
    "mpc_headroom_20": "Margin MPC",
    "mpc_robust": "Robust MPC",
    "rule": "Self-consumption rule",
}


def describe_run(controller: str, attack: dict | None) -> str:
    """One line for the live view: which controller runs against which attack."""
    controller = CONTROLLER_LABELS.get(controller, controller)
    if not attack or attack.get("type", "none") == "none":
        return f"{controller}, no attack"
    kind = {"bias": f"{attack.get('mode', 'optimistic')} bias", "rl": "learned"}.get(
        attack["type"], attack["type"]
    )
    return f"{controller}, {kind} attack up to {attack['epsilon']:.0%}"


def build_attacker(spec: dict | None) -> BaseAttacker | None:
    """Build an attacker from ``{"type": ..., "epsilon": ..., ...}``; ``none`` gives no attacker."""
    if not spec or spec.get("type", "none") == "none":
        return None
    spec = dict(spec)
    kind = spec.pop("type")

    if kind == "noise":
        return NoiseAttacker(**spec)
    if kind == "bias":
        return BiasAttacker(**spec)
    if kind == "rl":
        from app.src.attacks.rl_attacker import RLAttacker

        return RLAttacker(**spec)
    raise ValueError(f"Unknown attacker type '{kind}'")
