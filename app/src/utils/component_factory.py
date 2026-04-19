import importlib
import numpy as np
from app.src.config.component_registery import COMPONENT_REGISTRY


def _import_from_path(class_path: str):
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def build_components_and_action(config: dict) -> tuple[dict, dict]:
    components = {}
    action = {}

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

        if spec.get("controllable"):
            value = spec.get("action", 0.0)
            values = value if isinstance(value, list) else [value]
            action[name] = np.array(values, dtype=np.float32)

    return components, action
