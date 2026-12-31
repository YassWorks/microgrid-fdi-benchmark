"""
The single bus as a wide bar.

Sources sit above the bar, batteries and loads below it, each joined to the bar
by a band as wide as its power. Inside the bar, two strips on one kW scale show
what feeds the bus and what draws from it. They always end at the same place;
when supply falls short, the missing part is hatched red.
"""

from dataclasses import dataclass

import pygame

from app.src.env.rendering.draw import (
    arrowhead,
    draw_text,
    hatched_rect,
    icon,
    meter,
    rounded_rect,
    text_width,
)
from app.src.env.rendering.layout import (
    BOTTOM_KINDS,
    MAX_CARD_W,
    MIN_CARD_W,
    TOP_KINDS,
    Layout,
    card_rects,
    fit_devices,
)
from app.src.env.rendering.palette import Color, Theme, ink_on, mix
from app.src.env.rendering.snapshot import IDLE_KW, MISMATCH_KW, Device, Snapshot

Rect = pygame.Rect
Tooltip = tuple[Rect, list[str]]

KIND_LABELS = {
    "solar": "Solar",
    "wind": "Wind",
    "battery": "Battery",
    "grid": "Grid",
    "load": "Demand",
    "spilled": "Spilled",
}
# The controller keeps a small margin to the grid limits, so "at the limit" starts below 100%.
AT_LIMIT = 0.99


@dataclass(frozen=True)
class Geometry:
    """Places of the cards and the bus for one window size."""

    top: list[tuple[Device, Rect]]
    bottom: list[tuple[Device, Rect]]
    bus: Rect
    kw_to_px: float

    @property
    def cards(self) -> list[tuple[Device, Rect]]:
        return self.top + self.bottom


def nice_ceiling(value: float) -> float:
    """Smallest round axis limit that holds ``value``."""
    limits = (50, 100, 150, 200, 250, 300, 400)
    factor = 1
    while value > limits[-1] * factor:
        factor *= 10
        limits = (50, 60, 80, 100, 150, 200, 250, 300, 400)
    return next(limit * factor for limit in limits if value <= limit * factor)


def tick_count(limit: float) -> int:
    """Number of equal parts of an axis that gives round tick values."""
    digits = f"{limit:.0f}".rstrip("0")
    return {"5": 5, "25": 5, "3": 3, "6": 3, "15": 3}.get(digits, 4)


def compute_geometry(layout: Layout, devices: list[Device]) -> Geometry:
    px, area = layout.px, layout.diagram
    full = area.h >= px(420)
    card_h = px(122 if full else 92)
    # The bus is the main thing to read, so it gets a third of the free height
    free = area.h - 2 * card_h
    bus_h = max(px(88), min(px(190), free // 3))
    feeder = max(px(18), min(px(180), (free - bus_h) // 2))
    height = 2 * (card_h + feeder) + bus_h
    block = Rect(area.x, area.y + max(0, (area.h - height) // 2), area.w, height)

    rows = []
    for kinds, at_top in ((TOP_KINDS, True), (BOTTOM_KINDS, False)):
        row = fit_devices(devices, kinds, area.w, px(MIN_CARD_W + 10))
        rects = card_rects(len(row), block, card_h, px(12), px(MAX_CARD_W), at_top)
        rows.append(list(zip(row, rects, strict=True)))

    bus = Rect(area.x, block.y + card_h + feeder, area.w, bus_h)
    largest = max((d.limit_kw for row in rows for d, _ in row), default=1.0)
    return Geometry(rows[0], rows[1], bus, px(52) / max(largest, 1.0))


# --- Cards


def card_caption(device: Device, demand: float) -> tuple[str, bool]:
    """The line under the meter, and whether it is a warning."""
    if device.kind in ("solar", "wind"):
        curtailed = device.available - device.power
        if curtailed > MISMATCH_KW:
            return f"{curtailed:.1f} curtailed", True
        return f"of {device.limit_kw:.0f} kW", False
    if device.kind == "battery":
        if device.overridden:
            way = "out" if device.requested > 0 else "in"
            return f"asked {abs(device.requested):.1f} {way}", True
        return f"{device.soc:.0%} full", False
    if device.kind == "grid":
        if abs(device.power) >= AT_LIMIT * device.limit_kw:
            return "at the limit", True
        return f"limit {device.limit_kw:.0f} kW", False
    share = abs(device.power) / demand if demand > 0 else 0.0
    return f"{share:.0%} of total", False


def state_word(device: Device) -> str:
    if device.idle:
        return "idle"
    words = {"battery": ("discharge", "charge"), "grid": ("import", "export")}
    pair = words.get(device.kind)
    return "" if pair is None else pair[0 if device.power > 0 else 1]


def draw_cards(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    geometry: Geometry,
    snapshot: Snapshot,
) -> list[Tooltip]:
    px = layout.px
    tooltips = []
    for device, rect in geometry.cards:
        color = theme.kinds[device.kind]
        caption, warn = card_caption(device, snapshot.demand)
        rounded_rect(
            surface,
            rect,
            px(12),
            theme.surface,
            theme.warning if warn else theme.border,
        )
        pad = px(12)
        left, right, inner = rect.x + pad, rect.right - pad, rect.w - 2 * pad

        y = rect.y + px(21)
        glyph = icon(device.kind, px(17), color)
        surface.blit(glyph, (left, y - glyph.get_height() // 2))
        name = device.name + (f" ×{device.count}" if device.count > 1 else "")
        word = state_word(device)
        if device.kind == "battery":
            # The caption holds the charge unless a warning takes its place
            word = f"{device.soc:.0%}" if warn else ""
        word_w = text_width(word, px(12)) if word else 0
        if word and px(23) + text_width(name, px(13)) + px(8) + word_w <= inner:
            draw_text(surface, word, (right, y), px(12), theme.muted, align="right")
        draw_text(
            surface,
            name,
            (left + px(23), y),
            px(13),
            theme.muted,
            max_width=inner - px(23),
        )

        y = rect.y + px(51)
        value = f"{abs(device.power):.1f}"
        used = draw_text(surface, value, (left, y), px(24), theme.text, bold=True)
        used += px(4)
        if used + text_width("kW", px(13)) <= inner:
            draw_text(surface, "kW", (left + used, y + px(4)), px(13), theme.muted)

        bar = Rect(left, rect.y + px(74), inner, px(6))
        if device.kind == "battery":
            meter(
                surface,
                bar,
                device.soc,
                color,
                theme.raised,
                tick=device.min_soc,
                tick_color=theme.muted,
            )
        elif device.kind == "load":
            share = -device.power / snapshot.demand if snapshot.demand > 0 else 0.0
            meter(surface, bar, share, color, theme.raised)
        else:
            limit = max(device.limit_kw, 1e-6)
            ghost = None if device.available is None else device.available / limit
            meter(
                surface,
                bar,
                abs(device.power) / limit,
                color,
                theme.raised,
                ghost=ghost,
            )
        if rect.h >= px(110):
            draw_text(
                surface,
                caption,
                (left, rect.y + px(100)),
                px(12),
                theme.warning if warn else theme.muted,
                bold=warn,
                max_width=inner,
            )
        tooltips.append((rect, _device_tooltip(device)))
    return tooltips


def _device_tooltip(device: Device) -> list[str]:
    word = state_word(device)
    lines = [device.name, f"Power: {abs(device.power):.1f} kW {word}".rstrip()]
    if device.available is not None:
        lines.append(f"Available: {device.available:.1f} kW")
    if device.requested is not None:
        lines.append(f"Controller asked: {device.requested:.1f} kW")
    if device.soc is not None:
        stored = device.soc * device.capacity_kwh
        lines.append(f"Stored: {stored:.0f} of {device.capacity_kwh:.0f} kWh")
        lines.append(f"Discharge stops at {device.min_soc:.0%}")
    if device.kind == "grid":
        lines.append(f"Limit: {device.limit_kw:.0f} kW")
    return lines


# --- Feeders


def draw_feeders(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    geometry: Geometry,
    shown: dict[str, float],
    phase: float,
) -> None:
    """Bands between the cards and the bus. ``shown`` holds the animated powers."""
    px, bus = layout.px, geometry.bus
    for row, above in ((geometry.top, True), (geometry.bottom, False)):
        for device, rect in row:
            y0, y1 = (rect.bottom, bus.top) if above else (bus.bottom, rect.top)
            x = rect.centerx
            color = theme.kinds[device.kind]
            power = shown.get(device.name, device.power)

            if device.overridden:
                w = max(2, round(abs(device.requested) * geometry.kw_to_px))
                ghost = mix(theme.bg, color, 0.28)
                surface.fill(ghost, (x - w // 2, y0, w, y1 - y0))
            if abs(power) < IDLE_KW:
                surface.fill(theme.border, (x - 1, y0, 2, y1 - y0))
                continue
            w = max(px(3), round(abs(power) * geometry.kw_to_px))
            surface.fill(mix(theme.bg, color, 0.72), (x - w // 2, y0, w, y1 - y0))
            into_bus = power > 0
            _draw_arrows(
                surface,
                layout,
                Rect(x - w // 2, y0, w, y1 - y0),
                mix(color, theme.text, 0.55),
                up=into_bus != above,
                phase=phase,
            )


def _draw_arrows(
    surface: pygame.Surface,
    layout: Layout,
    band: Rect,
    color: Color,
    up: bool,
    phase: float,
) -> None:
    """Chevrons that travel along the band in the direction of the power."""
    px = layout.px
    size = max(px(9), min(px(18), round(band.w * 0.5)))
    sprite = arrowhead(size, round(size * 0.8), color, up)
    spacing = px(34)
    offset = (phase * spacing) % spacing
    previous = surface.get_clip()
    surface.set_clip(band.inflate(2 * size, 0))
    y = band.top - spacing + (spacing - offset if up else offset)
    while y < band.bottom + spacing:
        surface.blit(sprite, (band.centerx - size // 2, round(y)))
        y += spacing
    surface.set_clip(previous)


# --- Bus


def strip_segments(snapshot: Snapshot) -> tuple[list, list]:
    """``(key, kW)`` of what feeds the bus and of what draws from it, in drawing order."""
    sources = [(f"in:{k}", v) for k, v in snapshot.sources.items()]
    sources.append(("in:unserved", snapshot.unserved))
    sinks = [(f"out:{k}", v) for k, v in snapshot.sinks.items()]
    return sources, sinks


def draw_bus(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    geometry: Geometry,
    snapshot: Snapshot,
    shown: dict[str, float],
    scale_kw: float,
) -> list[Tooltip]:
    """The bar with its two strips and the kW scale between them."""
    px, bus = layout.px, geometry.bus
    short = snapshot.unserved > IDLE_KW
    rounded_rect(
        surface, bus, px(14), theme.surface, theme.critical if short else theme.muted
    )

    label_w = px(124)
    x0, width = bus.x + label_w, bus.w - label_w - px(18)
    inset = max(px(12), round(bus.h * 0.12))
    strip_h = (bus.h - 2 * inset - px(28)) // 2
    top = Rect(x0, bus.y + inset, width, strip_h)
    bottom = Rect(x0, bus.bottom - inset - strip_h, width, strip_h)
    sources, sinks = strip_segments(snapshot)

    supplied = sum(v for key, v in sources if key != "in:unserved")
    for strip, label, total in (
        (top, "In", supplied),
        # With load shed, the sinks are what was needed, not what was delivered
        (bottom, "Need" if short else "Out", sum(v for _, v in sinks)),
    ):
        left = bus.x + px(16)
        draw_text(surface, label, (left, strip.centery), px(13), theme.muted)
        draw_text(
            surface,
            f"{total:.0f} kW",
            (x0 - px(12), strip.centery),
            px(14),
            theme.text,
            bold=True,
            align="right",
        )

    middle = (top.bottom + bottom.top) // 2
    ticks = tick_count(scale_kw)
    # On a narrow bus, the end of the scale matters more than the ticks before it
    last_w = text_width(f"{scale_kw:.0f} kW", px(11))
    free_until = x0 + width - last_w - px(8)
    for i in range(ticks + 1):
        x = x0 + round(width * i / ticks)
        surface.fill(theme.border, (x, top.top, 1, top.h))
        surface.fill(theme.border, (x, bottom.top, 1, bottom.h))
        align = "left" if i == 0 else "right" if i == ticks else "center"
        text = f"{scale_kw * i / ticks:.0f}" + (" kW" if i == ticks else "")
        if 0 < i < ticks and x + text_width(text, px(11)) / 2 > free_until:
            continue
        draw_text(
            surface,
            text,
            (x, middle),
            px(11),
            theme.muted,
            align=align,
        )

    tooltips = []
    end = 0.0
    for strip, segments in ((top, sources), (bottom, sinks)):
        total = sum(v for _, v in segments)
        x = float(strip.x)
        for key, value in segments:
            w = shown.get(key, value) / scale_kw * strip.w
            rect = Rect(round(x), strip.y, round(x + w) - round(x) - 2, strip.h)
            x += w
            if rect.w < 1:
                continue
            _draw_segment(surface, layout, theme, rect, strip, key, value)
            share = value / total if total > 0 else 0.0
            tooltips.append(
                (
                    rect,
                    [_segment_name(key), f"{value:.1f} kW, {share:.0%} of this strip"],
                )
            )
        end = x
    if snapshot.charging_cut > IDLE_KW:
        tooltips.append(
            _draw_charging_cut(surface, layout, theme, bottom, end, snapshot, scale_kw)
        )
    return tooltips


def _draw_charging_cut(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    strip: Rect,
    end: float,
    snapshot: Snapshot,
    scale_kw: float,
) -> Tooltip:
    """Charging that the interlock stopped: past the end of the strip, not part of the balance."""
    px, cut = layout.px, snapshot.charging_cut
    rect = Rect(round(end), strip.y, max(2, round(cut / scale_kw * strip.w)), strip.h)
    color = theme.kinds["battery"]
    pale = mix(theme.surface, color, 0.15)
    hatched_rect(surface, rect, px(10), mix(theme.surface, color, 0.5), pale)
    texts = (f"Charging cut  {cut:.1f}", f"Cut  {cut:.0f}")
    _label_beside(surface, layout, theme, rect, strip, texts, theme.warning)
    return rect, [
        "Charging cut by the protection",
        f"{cut:.1f} kW, to avoid shedding load",
    ]


def _segment_name(key: str) -> str:
    side, kind = key.split(":")
    names = {
        "in:unserved": "Load shed",
        "in:battery": "Battery discharge",
        "out:battery": "Battery charge",
        "in:grid": "Grid import",
        "out:grid": "Grid export",
    }
    return names.get(f"{side}:{kind}", KIND_LABELS.get(kind, kind))


def _label_beside(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    rect: Rect,
    strip: Rect,
    texts: tuple[str, str],
    color: Color,
) -> None:
    """
    Label right of the last segment, or on a plate over its end when that is
    too tight. ``texts`` holds the full label and a short one for narrow windows.
    """
    px = layout.px
    x = rect.right + px(10)
    text = texts[0]
    if x + text_width(text, px(13), True) > strip.right:
        text = texts[1]
    w = text_width(text, px(13), True)
    if x + w <= strip.right:
        # Clear the scale line behind the label
        surface.fill(theme.surface, (x - px(4), rect.y, w + px(8), rect.h))
    else:
        x = strip.right - w - px(8)
        plate = Rect(x - px(6), rect.centery - px(11), w + px(12), px(22))
        rounded_rect(surface, plate, px(5), theme.surface, color)
    draw_text(surface, text, (x, rect.centery), px(13), color, bold=True)


def _draw_segment(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    rect: Rect,
    strip: Rect,
    key: str,
    value: float,
) -> None:
    px = layout.px
    kind = key.split(":")[1]
    name = _segment_name(key)
    if kind in ("unserved", "spilled"):
        color = theme.critical if kind == "unserved" else theme.muted
        hatched_rect(surface, rect, px(10), color, mix(theme.surface, color, 0.35))
        ink = (255, 255, 255)
    else:
        color = theme.kinds[kind]
        rounded_rect(surface, rect, px(4), color)
        ink = ink_on(color)

    if value < IDLE_KW:
        return
    # The longest label that fits inside the segment
    for text in (f"{name}  {value:.1f}", f"{KIND_LABELS.get(kind, name)}  {value:.0f}"):
        w = text_width(text, px(13), True)
        if w + px(14) <= rect.w:
            if kind in ("unserved", "spilled"):
                plate = Rect(0, 0, w + px(12), px(20))
                plate.center = rect.center
                rounded_rect(surface, plate, px(5), color)
            draw_text(
                surface, text, rect.center, px(13), ink, bold=True, align="center"
            )
            return
    # Missing power is the last segment, so its label can go next to it
    if kind == "unserved":
        texts = (f"{name}  {value:.1f}", f"Shed  {value:.0f}")
        _label_beside(surface, layout, theme, rect, strip, texts, theme.critical)
