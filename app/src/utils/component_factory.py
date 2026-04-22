import importlib
from app.src.config.component_registery import COMPONENT_REGISTRY


def _import_from_path(class_path: str):
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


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
