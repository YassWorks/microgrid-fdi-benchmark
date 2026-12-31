"""Responsive layout: where everything goes for a given window size."""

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


@dataclass(frozen=True)
class Layout:
    """Regions of the window. ``panels`` is empty when there is no room for them."""

    scale: float
    header: Rect
    diagram: Rect
    panels: list[Rect]
    footer: Rect

    def px(self, value: float) -> int:
        return max(1, round(value * self.scale))


def interface_scale(size: tuple[int, int]) -> float:
    """Text and controls grow on large windows and shrink a little on small ones."""
    return max(0.8, min(2.5, min(size[0] / 1500, size[1] / 900)))


def compute_layout(
    size: tuple[int, int], controls: bool = True, scale: float | None = None
) -> Layout:
    """
    Wide windows get the panels in a column on the right, tall ones in a row
    under the diagram, and small ones show the diagram alone. Saved frames have
    no ``controls``, so the body takes their space. ``scale`` replaces the
    interface scale that follows from the window size.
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

    panels: list[Rect] = []
    diagram = body.copy()
    gap = px(14)
    if w >= 1180 * scale and body.h >= 560 * scale:
        side = px(SIDE_PANEL_W)
        diagram.w = body.w - side - gap * 2
        heights = (px(196), px(150))
        y = body.top
        for height in heights:
            panels.append(Rect(body.right - side, y, side, height))
            y += height + gap
        panels.append(Rect(body.right - side, y, side, body.bottom - y))
    elif body.h >= 730 * scale and body.w >= 800 * scale:
        row = px(250)
        diagram.h = body.h - row - gap
        width = (body.w - 2 * gap) // 3
        panels = [
            Rect(body.left + i * (width + gap), body.bottom - row, width, row)
            for i in range(3)
        ]
    return Layout(scale, header, diagram, panels, footer)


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
