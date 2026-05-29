"""Flow animation helpers for power wires."""

import math

import pygame

from app.src.env.rendering.palette import COLORS


WIRE_OFFSET = 12  # px to separate actual and requested wires


def draw_dashed_line(
    surface: pygame.Surface,
    color: tuple,
    start: tuple[int, int],
    end: tuple[int, int],
    dash_length: int = 10,
    gap_length: int = 6,
    width: int = 2,
) -> None:
    """Draw a dashed line between two screen points."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dist = math.hypot(dx, dy)
    if dist == 0:
        return
    nx, ny = dx / dist, dy / dist
    pos = 0.0
    draw = True
    while pos < dist:
        seg = dash_length if draw else gap_length
        seg = min(seg, dist - pos)
        if draw:
            a = (int(start[0] + nx * pos), int(start[1] + ny * pos))
            b = (
                int(start[0] + nx * (pos + seg)),
                int(start[1] + ny * (pos + seg)),
            )
            pygame.draw.line(surface, color, a, b, width)
        pos += seg
        draw = not draw


def _perp_offset(
    start: tuple[int, int],
    end: tuple[int, int],
    offset: float,
) -> tuple[float, float]:
    """Return a perpendicular offset vector of length ``offset``."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return (0.0, 0.0)
    # Normalise and rotate 90 degrees CCW -> (-dy, dx)
    return (-dy / length * offset, dx / length * offset)


def draw_flow_arrow(
    surface: pygame.Surface,
    center: tuple[int, int],
    direction: tuple[float, float],
    color: tuple,
    size: int = 10,
) -> None:
    """Draw a filled arrowhead triangle pointing along ``direction``."""
    dx, dy = direction
    # Normalize
    length = math.hypot(dx, dy)
    if length == 0:
        return
    dx, dy = dx / length, dy / length

    # Arrow tip (front)
    tip_x = center[0] + dx * size
    tip_y = center[1] + dy * size

    # Perpendicular for base
    perp_x = -dy
    perp_y = dx
    base_x = center[0] - dx * size * 0.6
    base_y = center[1] - dy * size * 0.6

    # Two base corners
    left_x = base_x + perp_x * size * 0.5
    left_y = base_y + perp_y * size * 0.5
    right_x = base_x - perp_x * size * 0.5
    right_y = base_y - perp_y * size * 0.5

    pygame.draw.polygon(
        surface,
        color,
        [(int(tip_x), int(tip_y)), (int(left_x), int(left_y)), (int(right_x), int(right_y))],
    )


def draw_flow_arrows(
    surface: pygame.Surface,
    start: tuple[int, int],
    end: tuple[int, int],
    power: float,
    phase: float,
    color: tuple,
    base_speed: float = 0.003,
    spacing_px: int = 45,
    min_size: int = 6,
    max_size: int = 16,
) -> None:
    """Draw animated colored arrows traveling along a wire.

    Arrows point from ``start`` toward ``end``.  Size scales with ``abs(power)``
    so big flows are immediately visible.
    """
    if abs(power) < 0.1:
        return
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    n_arrows = max(1, int(length / spacing_px))
    speed = base_speed * abs(power)
    offset = (phase * speed) % 1.0

    # Arrow size scales with |power| (clamped)
    size = min(max_size, max(min_size, int(4 + abs(power) * 0.15)))

    for i in range(n_arrows):
        t = ((i / n_arrows) + offset) % 1.0
        x = int(start[0] + t * dx)
        y = int(start[1] + t * dy)
        draw_flow_arrow(surface, (x, y), (dx / length, dy / length), color, size=size)


class FlowState:
    """Tracks requested vs actual flow for a single component wire."""

    def __init__(self, name: str, comp_type: str):
        self.name = name
        self.comp_type = comp_type
        self.requested_power = 0.0
        self.actual_power = 0.0

    def update(self, requested: float, actual: float) -> None:
        self.requested_power = requested
        self.actual_power = actual

    def draw_wire(
        self,
        surface: pygame.Surface,
        bus_screen: tuple[int, int],
        node_screen: tuple[int, int],
        phase: float,
        type_color: tuple,
    ) -> None:
        """Draw two parallel wires: actual (solid + arrows) and requested (amber dashed)."""
        # Determine direction endpoints based on component type and sign
        if self.comp_type == "generation":
            act_start, act_end = node_screen, bus_screen
        elif self.comp_type == "storage":
            act_start = node_screen if self.actual_power > 0 else bus_screen
            act_end = bus_screen if self.actual_power > 0 else node_screen
        elif self.comp_type == "load":
            act_start, act_end = bus_screen, node_screen
        elif self.comp_type == "grid":
            act_start = node_screen if self.actual_power < 0 else bus_screen
            act_end = bus_screen if self.actual_power < 0 else node_screen
        else:
            act_start, act_end = node_screen, bus_screen

        # Determine request endpoints (for the dashed line)
        if self.comp_type == "generation":
            req_start, req_end = node_screen, bus_screen
        elif self.comp_type == "storage":
            req_start = node_screen if self.requested_power > 0 else bus_screen
            req_end = bus_screen if self.requested_power > 0 else node_screen
        elif self.comp_type == "load":
            req_start, req_end = bus_screen, node_screen
        elif self.comp_type == "grid":
            req_start = node_screen if self.requested_power < 0 else bus_screen
            req_end = bus_screen if self.requested_power < 0 else node_screen
        else:
            req_start, req_end = node_screen, bus_screen

        # Compute perpendicular offsets so the two wires don't overlap
        ox, oy = _perp_offset(act_start, act_end, WIRE_OFFSET)

        # Draw requested flow (amber dashed) when it differs from actual
        if abs(self.requested_power - self.actual_power) > 0.5:
            req_color = (255, 165, 0)  # amber/orange
            rs = (int(req_start[0] - ox), int(req_start[1] - oy))
            re = (int(req_end[0] - ox), int(req_end[1] - oy))
            draw_dashed_line(
                surface,
                req_color,
                rs,
                re,
                dash_length=18,
                gap_length=10,
                width=3,
            )

        # Draw actual flow (solid colored line + colored arrows)
        a_s = (int(act_start[0] + ox), int(act_start[1] + oy))
        a_e = (int(act_end[0] + ox), int(act_end[1] + oy))
        pygame.draw.line(surface, type_color, a_s, a_e, width=4)
        draw_flow_arrows(
            surface, a_s, a_e, self.actual_power, phase, type_color
        )
