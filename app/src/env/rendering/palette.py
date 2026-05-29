"""Color palette for microgrid rendering."""

# Component type colors (RGB)
COLORS = {
    "bus": (255, 255, 255),
    "solar": (255, 215, 0),  # gold
    "wind": (0, 191, 255),  # deep sky blue
    "battery": (50, 205, 50),  # lime green
    "load": (255, 99, 71),  # tomato
    "grid": (147, 112, 219),  # medium purple
    "price": (255, 165, 0),  # orange
    "weather": (135, 206, 250),  # light sky blue
    "ems_bg": (40, 40, 50),
    "ems_border": (100, 100, 120),
    "panel_bg": (30, 30, 40, 200),
    "text": (230, 230, 230),
    "text_dim": (150, 150, 150),
    "wire": (180, 180, 180),
    "wire_request": (120, 120, 120),
    "dot": (255, 255, 255),
    "bg": (20, 20, 30),
}

ALARM_COLORS = {
    "blackout": (255, 0, 0),  # red
    "bankrupt": (255, 200, 0),  # gold/yellow
    "curtailment": (255, 140, 0),  # dark orange
    "warning": (255, 215, 0),  # gold
}

FLOW_COLORS = {
    "source_to_bus": (255, 255, 200),  # warm white
    "bus_to_sink": (200, 220, 255),  # cool white
}


def dim(color: tuple, factor: float = 0.5) -> tuple:
    """Dim an RGB color by a factor."""
    return tuple(int(c * factor) for c in color)


def blend(a: tuple, b: tuple, t: float) -> tuple:
    """Linearly blend two RGB colors. t=0 -> a, t=1 -> b."""
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))
