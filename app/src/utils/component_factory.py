import importlib

from app.src.config.component_registry import (
    ATTACKER_REGISTRY,
    COMPONENT_REGISTRY,
    COMPONENT_TYPE_MAP,
    EMS_REGISTRY,
)
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv


def _import_from_path(class_path: str):
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


_CONFIG_ATTACKER = object()


def build_penalties(config: dict) -> dict:
    penalties = config.get("penalties", {})
    return {key: float(value) for key, value in penalties.items()}


def build_components(config: dict) -> dict:
    components = {}

    for name, spec in config.get("components", {}).items():
        class_path = spec.get("class_path")
        comp_type = spec.get("type")

        cls = None
        if class_path:
            cls = _import_from_path(class_path)
        elif comp_type:
            registered = COMPONENT_REGISTRY.get(comp_type)
            if isinstance(registered, str):
                cls = _import_from_path(registered)
            else:
                cls = registered

        if cls is None:
            raise ValueError(f"Missing class_path/type for component '{name}'")

        components[name] = cls(name, spec.get("config", {}))

    return components


def build_attacker(config: dict):
    attacker_conf = config.get("attacker")
    if attacker_conf is None:
        return None

    if not attacker_conf.get("enabled", True):
        return None

    attacker_type = attacker_conf.get("type")
    if attacker_type is None:
        return None

    cls = ATTACKER_REGISTRY.get(attacker_type)
    if cls is None:
        raise ValueError(
            f"Unknown attacker type '{attacker_type}'. "
            f"Available: {list(ATTACKER_REGISTRY.keys())}"
        )

    enabled_surfaces = attacker_conf.get("enabled_surfaces")
    extra = {
        k: v
        for k, v in attacker_conf.items()
        if k not in ("type", "enabled", "enabled_surfaces")
    }
    return cls(enabled_surfaces=enabled_surfaces, **extra)


def build_system(
    config: dict,
    *,
    attacker=_CONFIG_ATTACKER,
) -> MicrogridSystem:
    comps = build_components(config)
    grid = config.get("grid", {})

    if attacker is _CONFIG_ATTACKER:
        attacker = build_attacker(config)

    return MicrogridSystem(
        components=comps,
        penalties=build_penalties(config),
        max_import_kw=float(grid.get("max_import_kw", 100.0)),
        max_export_kw=float(grid.get("max_export_kw", 100.0)),
        attacker=attacker,
    )


def build_env(
    config: dict,
    render_mode: str | None = None,
    *,
    attacker=_CONFIG_ATTACKER,
) -> MicrogridEnv:
    system = build_system(config, attacker=attacker)
    grid = config.get("grid", {})
    return MicrogridEnv(
        system=system,
        max_import_kw=float(grid.get("max_import_kw", 100.0)),
        max_export_kw=float(grid.get("max_export_kw", 100.0)),
        initial_balance=float(grid.get("initial_balance", 1000.0)),
        render_mode=render_mode,
    )


def build_component_types(config: dict) -> dict[str, str]:
    component_types = {}
    for name, spec in config.get("components", {}).items():
        comp_type_key = spec.get("type")
        if comp_type_key and comp_type_key in COMPONENT_TYPE_MAP:
            component_types[name] = COMPONENT_TYPE_MAP[comp_type_key]
        elif comp_type_key:
            cls = COMPONENT_REGISTRY.get(comp_type_key)
            if cls is not None:
                component_types[name] = cls(name, spec.get("config", {})).type
    return component_types


def build_ems(config: dict):
    ems_conf = config.get("ems", {})
    ems_type = ems_conf.get("type", "deterministic")
    ems_config = ems_conf.get("config", {})

    registered = EMS_REGISTRY.get(ems_type)
    if registered is None:
        raise ValueError(
            f"Unknown EMS type '{ems_type}'. Available: {list(EMS_REGISTRY.keys())}"
        )

    if isinstance(registered, str):
        cls = _import_from_path(registered)
    else:
        cls = registered

    component_types = build_component_types(config)

    if ems_type == "rl":
        return cls(
            model_path=ems_config.get("model_path"),
            vec_normalize_path=ems_config.get("vec_normalize_path"),
            env_training=ems_config.get("env_training", False),
            norm_reward=ems_config.get("norm_reward", False),
        )

    solver_conf = config.get("solver", {})
    solver_type = solver_conf.get("type", "myopic_lp")
    penalties = build_penalties(config)
    penalties["initial_balance"] = float(
        config.get("grid", {}).get("initial_balance", 1000.0)
    )
    return cls(
        component_types=component_types,
        solver_type=solver_type,
        penalties=penalties,
    )
