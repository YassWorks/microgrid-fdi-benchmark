"""Header and side panels: status, sensor readings, costs and the last two days."""

from collections import deque

import pygame

from app.src.env.rendering.diagram import AT_LIMIT, Tooltip, nice_ceiling
from app.src.env.rendering.draw import draw_text, polyline, rounded_rect, text_width
from app.src.env.rendering.layout import Layout
from app.src.env.rendering.palette import Theme, mix
from app.src.env.rendering.snapshot import IDLE_KW, MISMATCH_KW, PENALTY, Snapshot

Rect = pygame.Rect

# Errors below this are float32 rounding, not an attack.
CLEAN_ERROR = 1e-4


def clock(hour: int) -> str:
    return f"Day {hour // 24 + 1}, {hour % 24:02d}:00"


def money(value: float) -> str:
    return f"{'−' if value < 0 else ''}${abs(value):,.2f}"


def grid_label(snapshot: Snapshot) -> str:
    word = "import" if snapshot.grid_power >= 0 else "export"
    return f"{word} {abs(snapshot.grid_power):.0f} kW"


def status(snapshot: Snapshot, theme: Theme) -> tuple[str, tuple]:
    if snapshot.unserved > IDLE_KW:
        return f"Load shed: {snapshot.unserved:.1f} kW", theme.critical
    if snapshot.charging_cut > IDLE_KW:
        return (
            f"Protection cut charging by {snapshot.charging_cut:.0f} kW",
            theme.warning,
        )
    if snapshot.curtailed > MISMATCH_KW:
        return f"Curtailing {snapshot.curtailed:.0f} kW", theme.warning
    grid = next(d for d in snapshot.devices if d.kind == "grid")
    if abs(grid.power) >= AT_LIMIT * grid.limit_kw:
        return "Grid at its limit", theme.warning
    return "All load served", theme.good


def draw_header(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    caption: str,
    snapshot: Snapshot | None,
    shed_kwh: float,
    operating_cost: float,
) -> None:
    px, area = layout.px, layout.header
    y1, y2 = area.y + px(15), area.y + px(38)
    title = "Microgrid"
    left = area.x + text_width(title, px(20), True)
    if snapshot is None:
        draw_text(surface, title, (area.x, y1), px(20), theme.text, bold=True)
        draw_text(surface, caption, (area.x, y2), px(13), theme.muted)
        return

    # Status chip at the right edge
    text, color = status(snapshot, theme)
    chip = Rect(0, 0, text_width(text, px(13), True) + px(38), px(32))
    chip.midright = (area.right, area.centery)
    rounded_rect(surface, chip, chip.h // 2, mix(theme.bg, color, 0.16), color)
    dot = Rect(chip.x + px(13), chip.centery - px(4), px(8), px(8))
    rounded_rect(surface, dot, dot.h // 2, color)
    draw_text(
        surface,
        text,
        (dot.right + px(7), chip.centery),
        px(13),
        theme.text,
        bold=True,
    )

    # Tiles from the most to the least important; the last ones go first when narrow
    tiles = [
        ("Hour", clock(snapshot.hour)),
        ("Load shed so far", f"{shed_kwh:,.1f} kWh"),
        (
            "Operating cost so far" if operating_cost >= 0 else "Profit so far",
            money(abs(operating_cost)),
        ),
        ("Price", f"${snapshot.price:.3f}/kWh"),
    ]
    if snapshot.weather:
        tiles.append(("Wind", f"{snapshot.weather['wind_speed']:.1f} m/s"))
        tiles.append(("Clouds", f"{snapshot.weather['cloud_cover']:.0%}"))
    widths = [
        max(text_width(a, px(12)), text_width(b, px(16), True)) + px(30)
        for a, b in tiles
    ]
    # The caption says which run this is, so it keeps its room up to a third of the header
    caption_w = min(text_width(caption, px(13)), area.w // 3)
    room = chip.left - px(6) - max(left, area.x + caption_w) - px(30)
    while tiles and sum(widths) > room:
        tiles.pop()
        widths.pop()
    if not tiles:
        title = clock(snapshot.hour)  # narrow windows still show the hour
    draw_text(surface, title, (area.x, y1), px(20), theme.text, bold=True)
    x = chip.left - px(6) - sum(widths)
    draw_text(
        surface,
        caption,
        (area.x, y2),
        px(13),
        theme.muted,
        max_width=max(px(40), x - area.x - px(16)),
    )
    for (label, value), w in zip(tiles, widths, strict=True):
        draw_text(surface, label, (x, y1), px(12), theme.muted)
        draw_text(surface, value, (x, y2), px(16), theme.text, bold=True)
        x += w


def _panel(
    surface: pygame.Surface, layout: Layout, theme: Theme, rect: Rect, title: str
) -> Rect:
    """Panel background and title; returns the content area."""
    px = layout.px
    rounded_rect(surface, rect, px(12), theme.surface, theme.border)
    draw_text(
        surface,
        title,
        (rect.x + px(16), rect.y + px(22)),
        px(14),
        theme.text,
        bold=True,
    )
    return Rect(
        rect.x + px(16), rect.y + px(42), rect.w - px(32), rect.h - px(42) - px(12)
    )


def draw_sensors(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    rect: Rect,
    snapshot: Snapshot | None,
) -> None:
    """Real readings next to the ones the controller planned this hour with."""
    px = layout.px
    area = _panel(surface, layout, theme, rect, "What the controller sees")
    if snapshot is None or not snapshot.readings:
        draw_text(
            surface,
            "No readings yet",
            (area.x, area.y + px(12)),
            px(13),
            theme.muted,
        )
        return

    attacked = snapshot.worst_error > CLEAN_ERROR
    note = (
        f"Falsified by up to {snapshot.worst_error:.0%}"
        if attacked
        else "Sensors report the real values"
    )
    draw_text(
        surface,
        note,
        (area.x, area.y + px(6)),
        px(12),
        theme.warning if attacked else theme.muted,
        bold=attacked,
        max_width=area.w,
    )

    columns = (area.x + round(area.w * 0.55), area.x + round(area.w * 0.77), area.right)
    y = area.y + px(30)
    for x, text in zip(columns, ("Real", "Seen", "Error"), strict=True):
        draw_text(surface, text, (x, y), px(12), theme.muted, align="right")
    row_h = px(24)
    for reading in snapshot.readings:
        y += row_h
        digits = 3 if reading.unit.startswith("$") else 0
        off = abs(reading.error) > CLEAN_ERROR
        draw_text(
            surface,
            f"{reading.label}, {reading.unit}",
            (area.x, y),
            px(13),
            theme.muted,
            max_width=round(area.w * 0.42),
        )
        for x, value in zip(columns, (reading.real, reading.seen), strict=False):
            draw_text(
                surface,
                f"{value:.{digits}f}",
                (x, y),
                px(13),
                theme.text,
                bold=value is reading.seen and off,
                align="right",
            )
        error = f"{reading.error:+.1%}".replace("-", "−") if off else "0%"
        draw_text(
            surface,
            error,
            (columns[2], y),
            px(13),
            theme.warning if off else theme.muted,
            bold=off,
            align="right",
        )


def draw_costs(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    rect: Rect,
    snapshot: Snapshot | None,
) -> None:
    px = layout.px
    area = _panel(surface, layout, theme, rect, "Cost of this hour")
    if snapshot is None:
        return
    total = sum(snapshot.costs.values())
    draw_text(
        surface,
        money(total),
        (rect.right - px(16), rect.y + px(22)),
        px(16),
        theme.text,
        bold=True,
        align="right",
    )
    y = area.y + px(10)
    for label, value in snapshot.costs.items():
        alarm = label == PENALTY and value > 0
        color = theme.critical if alarm else theme.muted
        draw_text(surface, label, (area.x, y), px(13), color, bold=alarm)
        draw_text(
            surface,
            money(value),
            (area.right, y),
            px(13),
            theme.text,
            bold=alarm,
            align="right",
        )
        y += px(24)


def draw_history(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    rect: Rect,
    history: deque[Snapshot],
) -> list[Tooltip]:
    """Demand against renewables, grid power and stored energy over the last hours."""
    px = layout.px
    span = history.maxlen
    area = _panel(surface, layout, theme, rect, f"Last {span} hours")
    if not history:
        return []
    if any(s.unserved > IDLE_KW for s in history):
        w = text_width("Load shed", px(12))
        x, y = area.right - w, rect.y + px(22)
        draw_text(surface, "Load shed", (x, y), px(12), theme.muted)
        swatch = Rect(x - px(13), y - px(4), px(8), px(8))
        rounded_rect(surface, swatch, 2, mix(theme.surface, theme.critical, 0.6))

    peak = nice_ceiling(max(max(s.demand, s.renewables) for s in history))
    grid_peak = nice_ceiling(max(abs(s.grid_power) for s in history))
    now, kinds = history[-1], theme.kinds
    wind = [s.sources["wind"] / peak for s in history]
    renewables = [s.renewables / peak for s in history]
    demand = [s.demand / peak for s in history]
    grid = [0.5 + s.grid_power / grid_peak / 2 for s in history]
    stored = [s.stored_share for s in history]

    # Title, current value, color key, zero line, then (values, fill from, color, line)
    charts = [
        (
            f"Demand, 0 to {peak:.0f} kW",
            f"{now.demand:.0f}",
            ("solar", "wind"),
            0.0,
            [
                (renewables, wind, kinds["solar"], False),
                (wind, 0.0, kinds["wind"], False),
                (demand, None, kinds["load"], True),
            ],
        ),
        (
            f"Grid, ±{grid_peak:.0f} kW, import up",
            grid_label(now),
            (),
            0.5,
            [(grid, 0.5, kinds["grid"], True)],
        ),
        (
            "Stored at the end of the hour",
            f"{now.stored_share:.0%}",
            (),
            0.0,
            [(stored, 0.0, kinds["battery"], True)],
        ),
    ]
    # Drop charts from the end when the panel is short
    charts = charts[: max(1, min(len(charts), area.h // px(64)))]
    y = area.bottom - px(4)
    draw_text(surface, f"{span} h ago", (area.x, y), px(11), theme.muted)
    draw_text(surface, "now", (area.right, y), px(11), theme.muted, align="right")
    pitch = (area.h - px(10)) / len(charts)
    step = area.w / (span - 1)
    xs = [area.w - (len(history) - 1 - i) * step for i in range(len(history))]

    for k, (label, value, keys, zero, series) in enumerate(charts):
        top = area.y + round(k * pitch)
        y = top + px(8)
        x = area.x + draw_text(surface, label, (area.x, y), px(12), theme.muted)
        end = area.right - text_width(value, px(13), True)
        for kind in keys:
            x += px(14)
            if x + px(21) + text_width(kind.capitalize(), px(12)) > end:
                break
            swatch = Rect(x, y - px(4), px(8), px(8))
            rounded_rect(surface, swatch, 2, kinds[kind])
            x = swatch.right + px(5)
            x += draw_text(surface, kind.capitalize(), (x, y), px(12), theme.muted)
        draw_text(
            surface,
            value,
            (area.right, y),
            px(13),
            theme.text,
            bold=True,
            align="right",
        )

        plot = Rect(area.x, top + px(20), area.w, max(6, round(pitch) - px(28)))

        def to_y(share: float, height: int = plot.h) -> float:
            return 2 + (height - 4) * (1 - share)

        for i, s in enumerate(history):
            if s.unserved > IDLE_KW:
                # Both edges are rounded the same way, so neighbors leave no seam
                x, end = round(xs[i] - step / 2), round(xs[i] + step / 2)
                bar = Rect(plot.x + x, plot.y, max(2, end - x), plot.h)
                surface.fill(mix(theme.surface, theme.critical, 0.4), bar.clip(plot))
        for values, base, color, line in series:
            points = [(x, to_y(v)) for x, v in zip(xs, values, strict=True)]
            if base is None:
                floor = None
            elif isinstance(base, list):
                floor = [(x, to_y(v)) for x, v in zip(xs, base, strict=True)]
            else:
                floor = [(xs[0], to_y(base)), (xs[-1], to_y(base))]
            chart = polyline(
                plot.size,
                points,
                color,
                px(2) if line else 0,
                floor,
                60 if line else 190,
            )
            surface.blit(chart, plot.topleft)
        surface.fill(theme.muted, (plot.x, plot.y + round(to_y(zero)), plot.w, 1))

    tooltips = []
    for i, s in enumerate(history):
        lines = [
            clock(s.hour),
            f"Demand: {s.demand:.0f} kW",
            f"Renewables: {s.renewables:.0f} kW",
            f"Grid: {grid_label(s)}",
            f"Stored: {s.stored_share:.0%}",
        ]
        if s.unserved > IDLE_KW:
            lines.append(f"Load shed: {s.unserved:.1f} kW")
        x = area.x + round(xs[i] - step / 2)
        tooltips.append((Rect(x, area.y, max(1, round(step) + 1), area.h), lines))
    return tooltips
