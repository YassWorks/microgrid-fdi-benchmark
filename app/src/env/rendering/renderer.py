"""Live view of the microgrid in a Pygame window or as RGB frames."""

import math
import time
from collections import deque
from typing import Any

import numpy as np
import pygame

from app.src.env.rendering.diagram import (
    Tooltip,
    compute_geometry,
    draw_bus,
    draw_cards,
    draw_feeders,
    nice_ceiling,
    strip_segments,
)
from app.src.env.rendering.draw import draw_text, rounded_rect, text_width
from app.src.env.rendering.layout import Layout, compute_layout
from app.src.env.rendering.palette import THEMES
from app.src.env.rendering.panels import (
    draw_costs,
    draw_header,
    draw_history,
    draw_sensors,
)
from app.src.env.rendering.snapshot import Snapshot, build_snapshot
from app.src.env.rendering.widgets import KEY_COMMANDS, Playback, draw_controls

FPS = 60
# At full speed the numbers change with every frame, so fewer frames lose nothing
# and leave the time to the simulation.
FPS_AT_MAX = 30
HISTORY_HOURS = 48
# Time constant of the transitions between two hours.
EASE_SECONDS = 0.09


def _now_ms() -> float:
    return time.perf_counter() * 1000


class MicrogridRenderer:
    """
    Draws the simulated microgrid, one hour at a time.

    ``update`` takes the result of an hour, ``render`` draws a frame and
    ``play`` keeps the window alive until the next hour is due.
    """

    def __init__(
        self,
        components: dict[str, Any],
        render_mode: str,
        window_size: tuple[int, int] = (1500, 900),
        grid_limits: tuple[float, float] = (100.0, 100.0),
        caption: str = "",
        theme: str = "dark",
        ui_scale: float | None = None,
    ):
        self.components = components
        self.render_mode = render_mode
        self.grid_limits = grid_limits
        self.caption = caption
        self.theme_name = theme
        self.ui_scale = ui_scale

        pygame.font.init()
        if render_mode == "human":
            pygame.display.init()
            self.screen = pygame.display.set_mode(window_size, pygame.RESIZABLE)
            pygame.display.set_caption("Microgrid live view")
        else:
            self.screen = pygame.Surface(window_size)

        self.playback = Playback()
        self.snapshot: Snapshot | None = None
        self.history: deque[Snapshot] = deque(maxlen=HISTORY_HOURS)
        self.shed_kwh = 0.0
        self.operating_cost = 0.0

        self._shown: dict[str, float] = {}
        self._phase = 0.0
        self._static: pygame.Surface | None = None
        self._tooltips: list[Tooltip] = []
        self._targets: list[tuple[pygame.Rect, str]] = []
        self._last_frame_ms: float | None = None
        self._redraw = True

    @property
    def theme(self):
        return THEMES[self.theme_name]

    def reset_episode(self) -> None:
        """Forget the previous episode. The chosen speed and switches stay."""
        self.snapshot = None
        self.history.clear()
        self.shed_kwh = 0.0
        self.operating_cost = 0.0
        self._shown = {}
        self.playback.paused = False
        self._invalidate()

    def update(
        self,
        action: dict,
        out: dict,
        hour: int,
        readings: tuple[dict, dict] | None = None,
    ) -> None:
        """
        Show a dispatched hour.

        ``out`` is the result of ``MicrogridSystem.step`` for ``hour`` and
        ``readings`` the (real, seen) observations the controller had for it.
        """
        self.snapshot = build_snapshot(
            self.components, self.grid_limits, action, out, hour, readings
        )
        self.history.append(self.snapshot)
        self.shed_kwh += self.snapshot.unserved
        self.operating_cost += self.snapshot.operating_cost
        if self.snapshot.unserved > 1e-3 and self.playback.stop_on_shed:
            self.playback.paused = True
        self._invalidate()

    # --- Window loop

    def play(self) -> None:
        """Run the window until the next hour is due, or while paused."""
        start = _now_ms()
        clock = pygame.time.Clock()
        # At full speed the simulation must not wait for the screen
        if self.playback.delay_ms == 0 and not self.playback.paused:
            if self._ms_since_frame() < 1000 / FPS_AT_MAX:
                return
            self.process_events()
            self.render()
            if not self.playback.paused:
                return

        while True:
            self.process_events()
            if self.playback.take_step():
                self.render()
                return
            if not self.playback.paused or self._redraw or self._moving():
                self.render()
            if self.playback.paused:
                start = _now_ms() - self.playback.delay_ms / 2
            elif _now_ms() - start >= self.playback.delay_ms:
                return
            clock.tick(FPS)

    def process_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit
            if event.type == pygame.KEYDOWN and event.key in KEY_COMMANDS:
                self._apply(KEY_COMMANDS[event.key])
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for rect, command in self._targets:
                    if rect.collidepoint(event.pos):
                        self._apply(command)
                        break
            elif event.type in (pygame.VIDEORESIZE, pygame.WINDOWEXPOSED):
                self._invalidate()
            elif event.type in (pygame.MOUSEMOTION, pygame.WINDOWLEAVE):
                self._redraw = True

    def _apply(self, command: str) -> None:
        if command == "theme":
            self.theme_name = "light" if self.theme_name == "dark" else "dark"
            self._invalidate()
        else:
            self.playback.apply(command)
        self._redraw = True

    def _invalidate(self) -> None:
        self._static = None
        self._redraw = True

    def _ms_since_frame(self) -> float:
        if self._last_frame_ms is None:
            return math.inf
        return _now_ms() - self._last_frame_ms

    # --- Drawing

    def render(self, elapsed: float | None = None) -> np.ndarray | None:
        """
        Draw one frame; returns it as an array in ``rgb_array`` mode.

        ``elapsed`` is the time in seconds since the last saved frame of a clip.
        Without it, a saved frame shows the hour with all transitions finished.
        """
        live = self.render_mode == "human"
        if live:
            self.screen = pygame.display.get_surface()
            elapsed = min(0.1, self._ms_since_frame() / 1000)
        self._last_frame_ms = _now_ms()
        self._redraw = False

        layout = self._layout()
        theme = self.theme
        if self._static is None:
            self._draw_static(layout)
        self.screen.blit(self._static, (0, 0))
        tooltips = list(self._tooltips)

        if self.snapshot is not None:
            self._ease(math.inf if elapsed is None else elapsed)
            if elapsed is not None and not (live and self.playback.paused):
                self._phase += elapsed * 1.6
            geometry = compute_geometry(layout, self.snapshot.devices)
            draw_feeders(self.screen, layout, theme, geometry, self._shown, self._phase)
            peak = max(sum(s.sinks.values()) + s.charging_cut for s in self.history)
            tooltips += draw_bus(
                self.screen,
                layout,
                theme,
                geometry,
                self.snapshot,
                self._shown,
                nice_ceiling(peak),
            )

        if not live:
            return pygame.surfarray.array3d(self.screen).transpose(1, 0, 2)

        mouse = pygame.mouse.get_pos() if pygame.mouse.get_focused() else None
        self._targets = draw_controls(self.screen, layout, theme, self.playback, mouse)
        self._draw_tooltip(layout, tooltips, mouse)
        pygame.display.flip()
        return None

    def _layout(self) -> Layout:
        live = self.render_mode == "human"
        return compute_layout(self.screen.get_size(), live, self.ui_scale)

    def _draw_static(self, layout) -> None:
        """Draw what stays the same until the next hour or window change."""
        surface = pygame.Surface(self.screen.get_size())
        if self.render_mode == "human":
            surface = surface.convert()
        theme, snapshot = self.theme, self.snapshot
        surface.fill(theme.bg)
        draw_header(
            surface,
            layout,
            theme,
            self.caption,
            snapshot,
            self.shed_kwh,
            self.operating_cost,
        )
        self._tooltips = []
        if snapshot is not None:
            geometry = compute_geometry(layout, snapshot.devices)
            self._tooltips += draw_cards(surface, layout, theme, geometry, snapshot)
        else:
            draw_text(
                surface,
                "Waiting for the first hour",
                layout.diagram.center,
                layout.px(16),
                theme.muted,
                align="center",
            )
        panels = layout.panels
        if "sensors" in panels:
            draw_sensors(surface, layout, theme, panels["sensors"], snapshot)
        if "costs" in panels:
            draw_costs(surface, layout, theme, panels["costs"], snapshot)
        if "history" in panels:
            self._tooltips += draw_history(
                surface, layout, theme, panels["history"], self.history
            )
        self._static = surface

    def _targets_kw(self) -> dict[str, float]:
        sources, sinks = strip_segments(self.snapshot)
        geometry = compute_geometry(self._layout(), self.snapshot.devices)
        return {d.name: d.power for d, _ in geometry.cards} | dict(sources + sinks)

    def _ease(self, elapsed: float) -> None:
        """Move the drawn powers towards the ones of the current hour."""
        share = 1.0 - math.exp(-elapsed / EASE_SECONDS)
        shown = {}
        for key, target in self._targets_kw().items():
            value = self._shown.get(key, target)
            value += (target - value) * share
            shown[key] = target if abs(target - value) < 0.05 else value
        self._shown = shown

    def _moving(self) -> bool:
        return self.snapshot is not None and self._shown != self._targets_kw()

    def _draw_tooltip(self, layout, tooltips: list[Tooltip], mouse) -> None:
        if mouse is None:
            return
        lines = next(
            (t for rect, t in reversed(tooltips) if rect.collidepoint(mouse)), None
        )
        if lines is None:
            return
        px, theme = layout.px, self.theme
        w = max(text_width(t, px(13), i == 0) for i, t in enumerate(lines)) + px(24)
        box = pygame.Rect(mouse[0] + px(14), mouse[1] + px(14), w, 0)
        box.h = px(20) * len(lines) + px(14)
        box.clamp_ip(self.screen.get_rect())
        rounded_rect(self.screen, box, px(8), theme.raised, theme.muted)
        for i, text in enumerate(lines):
            draw_text(
                self.screen,
                text,
                (box.x + px(12), box.y + px(17) + i * px(20)),
                px(13),
                theme.text,
                bold=i == 0,
            )

    def close(self) -> None:
        # Pygame's font module stays loaded: cached fonts crash after it quits
        if self.render_mode == "human":
            pygame.display.quit()
