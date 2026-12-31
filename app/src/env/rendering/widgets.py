"""Playback controls: play/pause, one-hour step, speed and the stop-on-shed switch."""

from dataclasses import dataclass
from typing import ClassVar

import pygame

from app.src.env.rendering.draw import draw_text, icon, rounded_rect, text_width
from app.src.env.rendering.layout import Layout
from app.src.env.rendering.palette import Theme, ink_on

Rect = pygame.Rect


@dataclass
class Playback:
    """State of the controls. The renderer reads it, clicks and keys change it."""

    SPEEDS: ClassVar[tuple[float | None, ...]] = (0.25, 0.5, 1.0, 2.0, 4.0, None)
    LABELS: ClassVar[tuple[str, ...]] = ("0.25×", "0.5×", "1×", "2×", "4×", "Max")
    BASE_DELAY_MS: ClassVar[float] = 500.0

    speed: int = 2
    paused: bool = False
    stop_on_shed: bool = True
    step_requested: bool = False

    @property
    def delay_ms(self) -> float:
        """Time one simulated hour stays on screen; 0 at the maximum speed."""
        factor = self.SPEEDS[self.speed]
        return 0.0 if factor is None else self.BASE_DELAY_MS / factor

    def apply(self, command: str) -> None:
        if command == "pause":
            self.paused = not self.paused
        elif command == "step":
            self.paused = True
            self.step_requested = True
        elif command == "stop_on_shed":
            self.stop_on_shed = not self.stop_on_shed
        elif command.startswith("speed:"):
            self.speed = int(command.split(":")[1])

    def take_step(self) -> bool:
        """True once after a step was requested."""
        requested, self.step_requested = self.step_requested, False
        return requested


KEY_COMMANDS = {
    pygame.K_SPACE: "pause",
    pygame.K_RIGHT: "step",
    pygame.K_s: "stop_on_shed",
    pygame.K_t: "theme",
    **{
        key: f"speed:{i}"
        for i, key in enumerate(
            (
                pygame.K_1,
                pygame.K_2,
                pygame.K_3,
                pygame.K_4,
                pygame.K_5,
                pygame.K_6,
            )
        )
    },
}


def draw_controls(
    surface: pygame.Surface,
    layout: Layout,
    theme: Theme,
    playback: Playback,
    mouse: tuple[int, int] | None,
) -> list[tuple[Rect, str]]:
    """Draw the control bar and return the clickable areas with their commands."""
    px, area = layout.px, layout.footer
    size, h, y = px(14), area.h, area.y
    targets: list[tuple[Rect, str]] = []

    def button(rect: Rect, command: str, active: bool = False) -> Rect:
        hover = mouse is not None and rect.collidepoint(mouse)
        fill = theme.text if active else theme.raised if hover else theme.surface
        rounded_rect(surface, rect, px(9), fill, theme.border)
        targets.append((rect, command))
        return rect

    # Play/pause is the main action, so it is the filled one
    x = area.x
    label = "Play" if playback.paused else "Pause"
    w = px(48) + max(text_width(t, size, True) for t in ("Play", "Pause"))
    rect = button(Rect(x, y, w, h), "pause", active=True)
    ink = ink_on(theme.text)
    glyph = icon("play" if playback.paused else "pause", px(14), ink)
    surface.blit(glyph, (rect.x + px(14), rect.centery - glyph.get_height() // 2))
    draw_text(surface, label, (rect.x + px(36), rect.centery), size, ink, bold=True)
    x = rect.right + px(8)

    rect = button(Rect(x, y, px(44), h), "step")
    glyph = icon("next", px(14), theme.text)
    surface.blit(glyph, glyph.get_rect(center=rect.center))
    x = rect.right + px(16)

    # Speed: one segmented control, narrower in narrow windows. Below the width
    # its labels need, the number keys still set the speed.
    segment = min(px(52), (area.right - x) // len(playback.LABELS))
    labels = playback.LABELS if segment >= px(42) else ()
    label_size = size if segment >= px(52) else px(12)
    strip = Rect(x, y, segment * len(labels), h)
    if labels:
        rounded_rect(surface, strip, px(9), theme.surface, theme.border)
    for i, text in enumerate(labels):
        cell = Rect(x + i * segment, y, segment, h).inflate(-px(6), -px(6))
        selected = i == playback.speed
        if selected or (mouse is not None and cell.collidepoint(mouse)):
            rounded_rect(surface, cell, px(7), theme.raised)
        draw_text(
            surface,
            text,
            cell.center,
            label_size,
            theme.text if selected else theme.muted,
            bold=selected,
            align="center",
        )
        targets.append((cell, f"speed:{i}"))
    x = strip.right + px(16)

    text = "Pause when load is shed"
    if x + px(44) + text_width(text, size) <= area.right:
        rect = Rect(x, y, px(44) + text_width(text, size), h)
        track = Rect(x, area.centery - px(9), px(32), px(18))
        on = playback.stop_on_shed
        rounded_rect(surface, track, track.h // 2, theme.good if on else theme.border)
        knob = Rect(0, track.y + px(3), track.h - 2 * px(3), track.h - 2 * px(3))
        knob.x = track.right - knob.w - px(3) if on else track.x + px(3)
        rounded_rect(surface, knob, knob.h // 2, (255, 255, 255))
        draw_text(
            surface, text, (track.right + px(10), area.centery), size, theme.muted
        )
        targets.append((rect, "stop_on_shed"))
        x = rect.right

    hint = "Space: pause    →: next hour    1 to 6: speed    T: theme"
    if x + px(24) + text_width(hint, px(12)) <= area.right:
        draw_text(
            surface,
            hint,
            (area.right, area.centery),
            px(12),
            theme.muted,
            align="right",
        )
    return targets
