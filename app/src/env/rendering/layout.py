"""Responsive layout: where everything goes for a given window size."""

from collections.abc import Callable
from dataclasses import dataclass

import pygame

from app.src.env.rendering.snapshot import Device, merge_devices

Rect = pygame.Rect

TOP_KINDS = ("solar", "wind", "grid")
BOTTOM_KINDS = ("battery", "load")

# Sizes in design pixels, multiplied by the interface scale.
MIN_CARD_W = 104
MAX_CARD_W = 210
SIDE_PANEL_W = 340
SENSORS_H = 196
COSTS_H = 150
MIN_HISTORY_H = 180
MIN_DIAGRAM_H = 420
MAX_DIAGRAM_H = 800


@dataclass(frozen=True)
class Layout:
    """Regions of the window. ``panels`` holds only the panels there is room for."""

    scale: float
    header: Rect
    diagram: Rect
    panels: dict[str, Rect]
    footer: Rect

    def px(self, value: float) -> int:
        return max(1, round(value * self.scale))


def interface_scale(size: tuple[int, int]) -> float:
    """Text and controls grow on large windows and shrink a little on small ones."""
    w, h = size
    # Upright windows stack everything, so they need less width and more height
    fit = min(w / 960, h / 1500) if h > w else min(w / 1500, h / 900)
    return max(0.8, min(2.5, fit))


def compute_layout(
    size: tuple[int, int], controls: bool = True, scale: float | None = None
) -> Layout:
    """
    Wide windows get the panels in a column on the right, squarer ones in a row
    under the diagram, and upright ones stacked under it. Small windows leave
    out the panels that don't fit. Saved frames have no ``controls``, so the
    body takes their space. ``scale`` replaces the interface scale that follows
    from the window size.
    """
    w, h = size
    scale = scale or interface_scale(size)

    def px(value: float) -> int:
        return max(1, round(value * scale))

    pad = px(20)
    header = Rect(pad, px(14), max(1, w - 2 * pad), px(52))
    footer = Rect(pad, h - px(56), max(1, w - 2 * pad), px(40))
    top = header.bottom + px(14)
    end = footer.top - px(12) if controls else h - pad
    body = Rect(pad, top, header.w, max(1, end - top))

    panels: dict[str, Rect] = {}
    diagram = body.copy()
    gap = px(14)
    if h > w:
        diagram, panels = _stack(body, px)
    elif w >= 1180 * scale and body.h >= 560 * scale:
        side = px(SIDE_PANEL_W)
        diagram.w = body.w - side - gap * 2
        y = body.top
        for name, height in (("sensors", px(SENSORS_H)), ("costs", px(COSTS_H))):
            panels[name] = Rect(body.right - side, y, side, height)
            y += height + gap
        panels["history"] = Rect(body.right - side, y, side, body.bottom - y)
    elif body.h >= 730 * scale and body.w >= 800 * scale:
        row = px(250)
        diagram.h = body.h - row - gap
        width = (body.w - 2 * gap) // 3
        panels = {
            name: Rect(body.left + i * (width + gap), body.bottom - row, width, row)
            for i, name in enumerate(("sensors", "costs", "history"))
        }
    return Layout(scale, header, diagram, panels, footer)


def _stack(body: Rect, px: Callable[[float], int]) -> tuple[Rect, dict[str, Rect]]:
    """
    Diagram, sensors, costs and history from top to bottom.

    Sensors and costs share a row when they fit side by side. The diagram and
    the history split the height that is left.
    """
    gap = px(14)
    paired = body.w >= px(560)
    room = body.h - px(MIN_DIAGRAM_H)
    needs = {"sensors": px(SENSORS_H), "history": px(MIN_HISTORY_H)}
    if not paired:
        needs["costs"] = px(COSTS_H)
    kept = set()
    for name, height in needs.items():
        if room < height + gap:
            break
        kept.add(name)
        room -= height + gap

    fixed = sum(needs[name] + gap for name in kept - {"history"})
    diagram = Rect(body.x, body.y, body.w, body.h - fixed)
    if "history" in kept:
        shared = diagram.h - gap
        diagram.h = max(px(MIN_DIAGRAM_H), min(px(MAX_DIAGRAM_H), shared * 11 // 20))
        diagram.h = min(diagram.h, shared - px(MIN_HISTORY_H))

    panels = {}
    y = diagram.bottom + gap
    if "sensors" in kept:
        w = (body.w - gap) // 2 if paired else body.w
        panels["sensors"] = Rect(body.x, y, w, px(SENSORS_H))
        if paired:
            panels["costs"] = Rect(body.right - w, y, w, px(SENSORS_H))
        y += px(SENSORS_H) + gap
    if "costs" in kept:
        panels["costs"] = Rect(body.x, y, body.w, px(COSTS_H))
        y += px(COSTS_H) + gap
    if "history" in kept:
        panels["history"] = Rect(body.x, y, body.w, body.bottom - y)
    return diagram, panels


def fit_devices(
    devices: list[Device], kinds: tuple[str, ...], width: float, min_card_w: float
) -> list[Device]:
    """
    Devices of one row, in the order of ``kinds``.

    When the cards would get narrower than ``min_card_w``, the kind with the
    most devices is merged into one card, until the row fits.
    """
    groups = {kind: [d for d in devices if d.kind == kind] for kind in kinds}
    while sum(map(len, groups.values())) * min_card_w > width:
        largest = max(groups, key=lambda kind: len(groups[kind]))
        if len(groups[largest]) <= 1:
            break
        groups[largest] = [merge_devices(groups[largest])]
    return [device for group in groups.values() for device in group]


def card_rects(
    count: int, row: Rect, card_h: int, gap: int, max_w: int, at_top: bool
) -> list[Rect]:
    """Equal slots across ``row``, each with a centered card."""
    if count == 0:
        return []
    slot = row.w / count
    card_w = max(1, int(min(max_w, slot - gap)))
    y = row.top if at_top else row.bottom - card_h
    return [
        Rect(round(row.left + slot * (i + 0.5) - card_w / 2), y, card_w, card_h)
        for i in range(count)
    ]
