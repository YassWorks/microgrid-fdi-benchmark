"""Main Pygame renderer for the microgrid environment."""

import warnings
from typing import Any

import numpy as np

warnings.filterwarnings(
    "ignore",
    message=".*pkg_resources is deprecated as an API.*",
    category=UserWarning,
)
import pygame

from app.src.env.rendering.animator import FlowState
from app.src.env.rendering.layout import RadialLayout
from app.src.env.rendering.palette import ALARM_COLORS, COLORS
from app.src.env.rendering.widgets import PanHandler, PauseButton, SpeedSlider


class MicrogridRenderer:
    """Pygame-based renderer for a microgrid Gymnasium environment.

    Features
    --------
    * Auto-scaling radial layout (no overlaps, pan with left-drag)
    * Bidirectional dotted wires with animated flow dots
    * Ghosted dashed lines when EMS request was physically overridden
    * EMS decision HUD panel (request vs actual)
    * Speed slider (0.25x … MAX) + Pause/Play
    * Moderate alarms: blackout flash, curtailment pulse
    * External data badges on diagram + in panel
    """

    def __init__(
        self,
        components: dict[str, Any],
        render_mode: str,
        window_size: tuple[int, int] = (1500, 900),
    ):
        # Inject a synthetic grid component so it renders on the diagram
        # just like any physical component (node, icon, wire, flow arrows).
        self.components = dict(components)
        self.components["grid"] = type(
            "GridComp", (), {"type": "grid", "name": "grid"}
        )()

        self.render_mode = render_mode
        self.window_w, self.window_h = window_size

        pygame.init()
        if render_mode == "human":
            self.screen = pygame.display.set_mode(window_size)
            pygame.display.set_caption("Microgrid Simulation")
        else:
            self.screen = pygame.Surface(window_size)

        self.layout = RadialLayout(self.components, viewport_size=window_size)
        self.layout.center_camera()

        self.flow_states: dict[str, FlowState] = {
            name: FlowState(name, comp.type)
            for name, comp in self.components.items()
            if comp.type != "external"
        }

        # Fonts — base sizes; actual render size scales with zoom
        self._font_cache: dict[int, pygame.font.Font] = {}
        self._base_font_size = 18
        self._base_title_size = 24
        self._base_big_size = 32

        # Keep font aliases for widgets / panel drawing
        self.font = self._get_font(self._base_font_size)
        self.title_font = self._get_font(self._base_title_size)
        self.big_font = self._get_font(self._base_big_size)

        # Animation phase (increments each frame)
        self.phase = 0.0

        # UI widgets (screen-space coordinates) — larger
        self.slider = SpeedSlider(
            (self.window_w - 530, self.window_h - 60, 500, 44), self.font
        )
        self.pause_btn = PauseButton(
            (self.window_w - 660, self.window_h - 60, 120, 44), self.font
        )
        self.pan_handler = PanHandler(self.layout)

        # Alarm state
        self.blackout_flash = 0
        self.bankrupt_flash = 0
        self.curtailment_nodes: set[str] = set()
        self.flash_alpha = 0

        # External data cache
        self.price = 0.0
        self.weather: dict[str, Any] = {}

        # Color map per component type
        self._type_colors: dict[str, tuple] = {
            "generation": COLORS["solar"],
            "storage": COLORS["battery"],
            "load": COLORS["load"],
            "grid": COLORS["grid"],
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset_episode(self) -> None:
        """Clear per-episode alarm state so a new run starts clean."""
        self.blackout_flash = 0
        self.bankrupt_flash = 0
        self.curtailment_nodes = set()
        self._last_action = {}
        self._last_output = {}
        # Also release pause so the new episode doesn't start frozen
        self.pause_btn.paused = False

    def update(
        self,
        action: dict,
        out: dict,
        time: int = 0,
        balance: float = 0.0,
        terminated: bool = False,
    ) -> None:
        """Feed the latest action (EMS request) and step output (actual) into the renderer."""
        self.phase += 1.0
        self._last_action = action
        self._last_output = out
        self.time = time
        self.balance = balance

        # Update external data cache
        self._update_external_data(out)

        # Update flow states
        for name, state in self.flow_states.items():
            comp = self.components[name]
            actual = self._extract_actual(out, name, comp)
            # Loads are uncontrollable — EMS has no lever, so requested = actual.
            # Only generation, storage, and grid can diverge from EMS intent.
            if comp.type == "load":
                requested = actual
            else:
                requested = self._extract_requested(action, name, comp, out)
            state.update(requested, actual)

        # Alarm detection + auto-pause on blackout or bankruptcy
        if out.get("blackout", 0.0) > 0:
            self.blackout_flash = 45  # ~1.5s at 30fps
            self.pause_btn.paused = True  # freeze so user can inspect the failure
        elif terminated:
            # Episode ended but not from blackout → must be bankruptcy
            self.bankrupt_flash = 45
            self.pause_btn.paused = True
        else:
            self.blackout_flash = max(0, self.blackout_flash - 1)
            self.bankrupt_flash = max(0, self.bankrupt_flash - 1)

        self.curtailment_nodes = self._detect_curtailment(out)

    def process_events(self) -> None:
        """Pump pygame events (panning, zoom, widgets). Must be called each frame."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                # Widgets take precedence over panning
                if self.slider.handle_click(event.pos):
                    continue
                if self.pause_btn.handle_click(event.pos):
                    continue
            self.pan_handler.handle_event(event)

    @property
    def paused(self) -> bool:
        return self.pause_btn.paused

    def sleep(self) -> None:
        """Handle inter-step delay smoothly by running event/render loop at ~60fps.

        This decouples panning/zoom from simulation speed, so the camera stays
        buttery smooth even when the simulation is crawling at 0.25x.
        """
        delay = self.slider.get_step_delay_ms()
        start_ticks = pygame.time.get_ticks()
        was_paused = False

        while True:
            self.process_events()
            self.render()

            if self.paused:
                if not was_paused:
                    was_paused = True
                # Stay in the loop at ~60 fps until PLAY is clicked
                pygame.time.wait(16)
                continue

            # Just unpaused — clear lingering alarm flashes so they
            # don't leak into the next step / episode
            if was_paused:
                self.blackout_flash = 0
                self.bankrupt_flash = 0
                was_paused = False

            elapsed = pygame.time.get_ticks() - start_ticks
            if elapsed >= delay:
                break

            # Cap refresh at ~60 fps so we don't spin the CPU
            remaining = delay - elapsed
            pygame.time.wait(int(min(16, max(1, remaining))))

    def render(self) -> np.ndarray | None:
        """Draw one frame and return RGB array if ``render_mode == 'rgb_array'``."""
        # Sync layout viewport with current surface size (handles window resize)
        self.layout.set_viewport(self.screen.get_size())

        self.screen.fill(COLORS["bg"])

        # World-space drawing
        self._draw_wires()
        self._draw_bus()
        self._draw_component_nodes()
        self._draw_external_badges()

        # Screen-space UI / HUD — snap to right edge using current surface size
        surf_w, surf_h = self.screen.get_size()
        self._draw_ems_panel(surf_w, surf_h)
        self._draw_info_overlay(surf_w, surf_h)

        # Position widgets flush-right with padding, no overlap
        # Pause at far right, slider to its left with 20px gap
        self.pause_btn.x = surf_w - self.pause_btn.w - 24
        self.pause_btn.y = surf_h - self.pause_btn.h - 18
        self.pause_btn.draw(self.screen)

        self.slider.x = self.pause_btn.x - 20 - self.slider.w
        self.slider.y = self.pause_btn.y
        self.slider.draw(self.screen)

        self._draw_legend(surf_w, surf_h)
        self._draw_alarm_overlays(surf_w, surf_h)

        if self.render_mode == "human":
            pygame.display.flip()
            return None
        else:
            return pygame.surfarray.array3d(self.screen).transpose(1, 0, 2)

    def close(self) -> None:
        pygame.quit()

    # ------------------------------------------------------------------
    # Font cache (zoom-aware)
    # ------------------------------------------------------------------

    def _get_font(self, base_size: int) -> pygame.font.Font:
        """Return a font scaled by current zoom, caching by size."""
        scaled = max(8, min(48, int(base_size * self.layout.zoom)))
        if scaled not in self._font_cache:
            self._font_cache[scaled] = pygame.font.SysFont("monospace", scaled)
        return self._font_cache[scaled]

    # ------------------------------------------------------------------
    # Drawing helpers — world space
    # ------------------------------------------------------------------

    def _draw_wires(self) -> None:
        bus_screen = self.layout.world_to_screen(self.layout.bus_pos)
        for name, state in self.flow_states.items():
            node_screen = self.layout.world_to_screen(self.layout.positions[name])
            color = self._node_color(name)
            state.draw_wire(self.screen, bus_screen, node_screen, self.phase, color)

    def _draw_bus(self) -> None:
        rect = self.layout.get_bus_rect(bus_size=80)
        pygame.draw.rect(self.screen, COLORS["bus"], rect, border_radius=10)
        pygame.draw.rect(self.screen, (200, 200, 200), rect, width=4, border_radius=10)
        font = self._get_font(self._base_font_size)
        label = font.render("BUS", True, (0, 0, 0))
        self.screen.blit(
            label,
            (
                rect[0] + (rect[2] - label.get_width()) // 2,
                rect[1] + (rect[3] - label.get_height()) // 2,
            ),
        )

    def _draw_component_nodes(self) -> None:
        z = self.layout.zoom
        m = int(10 * z)  # margin
        icon_s = int(28 * z)  # icon size
        font = self._get_font(self._base_font_size)

        for name, comp in self.components.items():
            if comp.type == "external":
                continue
            rect = self.layout.get_node_rect(name)
            if rect is None:
                continue
            color = self._node_color(name)

            # Curtailment pulse
            if name in self.curtailment_nodes:
                pulse = int(14 * abs(np.sin(self.phase * 0.1)))
                glow = pygame.Surface(
                    (rect[2] + pulse * 2, rect[3] + pulse * 2), pygame.SRCALPHA
                )
                pygame.draw.rect(
                    glow,
                    (*ALARM_COLORS["curtailment"], 140),
                    glow.get_rect(),
                    border_radius=12,
                )
                self.screen.blit(glow, (rect[0] - pulse, rect[1] - pulse))

            # Node body
            pygame.draw.rect(self.screen, color, rect, border_radius=10)
            pygame.draw.rect(self.screen, (40, 40, 40), rect, width=3, border_radius=10)

            # Icon badge (scales with zoom)
            self._draw_node_icon(comp.type, name, rect[0] + m, rect[1] + m, icon_s)

            # Name text — right of icon, vertically centered with it
            name_text = font.render(name, True, (0, 0, 0))
            name_x = rect[0] + m + icon_s + m // 2
            name_y = rect[1] + m + (icon_s - name_text.get_height()) // 2
            self.screen.blit(name_text, (name_x, name_y))

            # Power value — below icon, same left margin
            actual = (
                self.flow_states[name].actual_power if name in self.flow_states else 0.0
            )
            power_text = font.render(f"{actual:.1f} kW", True, (0, 0, 0))
            power_y = rect[1] + m + icon_s + m // 2
            self.screen.blit(power_text, (rect[0] + m, power_y))

            # SOC bar for batteries — proportional to zoomed node width
            if comp.type == "storage":
                soc = self._extract_soc(name)
                bar_x = rect[0] + m
                bar_y = power_y + font.get_height() + m // 2
                bar_w = rect[2] - 2 * m
                bar_h = max(4, int(14 * z))
                pygame.draw.rect(
                    self.screen, (60, 60, 60), (bar_x, bar_y, bar_w, bar_h)
                )
                fill_w = int(bar_w * max(0.0, min(1.0, soc)))
                fill_color = (255, 60, 60) if soc < 0.25 else (60, 255, 60)
                pygame.draw.rect(self.screen, fill_color, (bar_x, bar_y, fill_w, bar_h))
                soc_label = font.render(f"SOC {soc:.0%}", True, (0, 0, 0))
                label_y = bar_y + bar_h + m // 3
                self.screen.blit(soc_label, (rect[0] + m, label_y))

    def _draw_node_icon(
        self, comp_type: str, name: str, x: int, y: int, size: int
    ) -> None:
        """Draw a small geometric icon for the component type."""
        cx, cy = x + size // 2, y + size // 2
        if comp_type == "generation":
            if "solar" in name.lower():
                # Sun = yellow circle with rays
                pygame.draw.circle(self.screen, (255, 220, 0), (cx, cy), size // 2 - 2)
            else:
                # Wind = cyan propeller-ish shape
                pygame.draw.circle(self.screen, (0, 200, 255), (cx, cy), size // 2 - 2)
        elif comp_type == "storage":
            # Battery = green rounded rect
            pygame.draw.rect(
                self.screen,
                (50, 220, 50),
                (x + 2, y + 4, size - 4, size - 8),
                border_radius=4,
            )
        elif comp_type == "load":
            # Load = house shape (red triangle on rect)
            pygame.draw.rect(
                self.screen,
                (255, 100, 80),
                (x + 4, y + 8, size - 8, size - 12),
                border_radius=3,
            )
        elif comp_type == "grid":
            # Grid = purple plug-ish circle
            pygame.draw.circle(self.screen, (180, 140, 255), (cx, cy), size // 2 - 2)
        else:
            pygame.draw.circle(self.screen, (200, 200, 200), (cx, cy), size // 2 - 2)

    def _draw_external_badges(self) -> None:
        """Small badges near relevant nodes showing price / weather."""
        # Price badge near grid
        if "grid" in [n for n, c in self.components.items() if c.type != "external"]:
            grid_rect = self.layout.get_node_rect("grid")
            if grid_rect:
                badge = self.font.render(f"${self.price:.2f}", True, COLORS["price"])
                self.screen.blit(badge, (grid_rect[0], grid_rect[1] - 26))

        # Weather badge near first generation component
        gen_names = [n for n, c in self.components.items() if c.type == "generation"]
        if gen_names and self.weather:
            first = gen_names[0]
            rect = self.layout.get_node_rect(first)
            if rect:
                temp = self.weather.get("temperature", 0.0)
                cloud = self.weather.get("cloud_cover", 0.0)
                wind = self.weather.get("wind_speed", 0.0)
                text = self.font.render(
                    f"T:{temp:.0f}C C:{cloud:.0%} W:{wind:.1f}",
                    True,
                    COLORS["weather"],
                )
                self.screen.blit(text, (rect[0], rect[1] - 26))

    # ------------------------------------------------------------------
    # Drawing helpers — screen space (HUD)
    # ------------------------------------------------------------------

    def _draw_ems_panel(self, surf_w: int, surf_h: int) -> None:
        """Top-right corner panel showing EMS decisions (request vs actual).

        Height auto-scales based on the number of controllable components
        so it never overflows with many batteries / generators.
        """
        pw = 460
        px = surf_w - pw - 20  # snap to right with padding
        py = 20

        # Count rows to compute dynamic height
        num_controllable = sum(
            1 for c in self.components.values() if c.type in ("generation", "storage")
        )
        has_grid = "grid" in self._last_action
        has_fallback = "_ems_fallback_reason" in self._last_action
        # Title(52) + rows(28ea) + grid(28) + external(~56) + fallback(24) + padding(32)
        ph = (
            52
            + (num_controllable * 28)
            + (28 if has_grid else 0)
            + 56
            + (24 if has_fallback else 0)
            + 32
        )
        ph = min(ph, surf_h - 100)  # cap so it doesn't eat the whole screen

        # Panel background
        s = pygame.Surface((pw, ph), pygame.SRCALPHA)
        s.fill(COLORS["panel_bg"])
        self.screen.blit(s, (px, py))
        pygame.draw.rect(
            self.screen,
            COLORS["ems_border"],
            (px, py, pw, ph),
            width=3,
            border_radius=8,
        )

        # Title + time of day on same line
        title = self.title_font.render("EMS Decisions", True, COLORS["text"])
        self.screen.blit(title, (px + 14, py + 12))
        hour = self.time % 24
        time_text = self.font.render(f"Hour {hour:02d}:00", True, COLORS["text_dim"])
        self.screen.blit(time_text, (px + pw - time_text.get_width() - 14, py + 16))

        y = py + 52
        # Render controllable physical components
        for name, comp in self.components.items():
            if comp.type not in ("generation", "storage"):
                continue
            state = self.flow_states.get(name)
            if state is None:
                continue

            req = state.requested_power
            act = state.actual_power
            matched = abs(req - act) < 0.5
            color = COLORS["text"] if matched else ALARM_COLORS["curtailment"]
            arrow = "=" if matched else "!="

            line = f"{name:14} {req:7.1f} -> {act:7.1f} {arrow}"
            text = self.font.render(line, True, color)
            self.screen.blit(text, (px + 14, y))

            # Mini gauge bar
            self._draw_mini_gauge(px + 280, y + 2, 160, 16, req, act, comp)
            y += 28

        # Grid is a virtual component — show it explicitly
        if has_grid:
            grid_req = self._to_float(self._last_action["grid"].get("p_set", 0.0))
            grid_act = self._to_float(self._last_output.get("grid_power", 0.0))
            matched = abs(grid_req - grid_act) < 0.5
            color = COLORS["text"] if matched else ALARM_COLORS["curtailment"]
            arrow = "=" if matched else "!="
            line = f"{'grid':14} {grid_req:7.1f} -> {grid_act:7.1f} {arrow}"
            text = self.font.render(line, True, color)
            self.screen.blit(text, (px + 14, y))
            grid_mock = type("obj", (object,), {"type": "grid"})()
            self._draw_mini_gauge(
                px + 280, y + 2, 160, 16, grid_req, grid_act, grid_mock
            )
            y += 28

        # External data in panel
        y += 8
        price_line = f"Price: ${self.price:.3f}/kWh"
        self.screen.blit(
            self.font.render(price_line, True, COLORS["price"]), (px + 14, y)
        )
        bal_color = (50, 255, 50) if self.balance >= 0 else (255, 80, 80)
        bal_line = f"Bal: ${self.balance:,.2f}"
        bal_text = self.font.render(bal_line, True, bal_color)
        self.screen.blit(bal_text, (px + pw - bal_text.get_width() - 14, y))
        y += 24
        if self.weather:
            w_line = (
                f"T:{self.weather.get('temperature', 0):.1f}C  "
                f"C:{self.weather.get('cloud_cover', 0):.1f}  "
                f"W:{self.weather.get('wind_speed', 0):.1f}"
            )
            self.screen.blit(
                self.font.render(w_line, True, COLORS["weather"]), (px + 14, y)
            )
            y += 24

        # Fallback note (one-step temporary indicator)
        if has_fallback:
            fallback_reason = self._last_action["_ems_fallback_reason"]
            note = self.font.render(
                f"[WARN] {fallback_reason}", True, ALARM_COLORS["curtailment"]
            )
            self.screen.blit(note, (px + 14, y))

    def _draw_mini_gauge(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        requested: float,
        actual: float,
        comp: Any,
    ) -> None:
        """Draw a tiny bidirectional gauge. Center = 0. Right = positive, Left = negative."""
        # Determine scale
        if getattr(comp, "type", None) == "storage":
            max_val = max(comp.max_charge_kw, comp.max_discharge_kw)
        elif getattr(comp, "type", None) == "grid":
            max_val = 100.0
        else:
            max_val = max(abs(requested), abs(actual), 1.0)

        cx = x + w // 2
        pygame.draw.rect(self.screen, (50, 50, 60), (x, y, w, h))
        pygame.draw.line(self.screen, (120, 120, 120), (cx, y), (cx, y + h), 1)

        def _to_px(val: float) -> int:
            return int((val / max_val) * (w // 2))

        # Requested marker (thin line)
        rpx = _to_px(requested)
        pygame.draw.line(
            self.screen, (255, 200, 100), (cx + rpx, y + 1), (cx + rpx, y + h - 1), 2
        )
        # Actual marker (filled block)
        apx = _to_px(actual)
        if abs(apx) >= 1:
            color = (50, 255, 50) if abs(requested - actual) < 0.5 else (255, 80, 80)
            rect = (min(cx, cx + apx), y + 3, abs(apx), h - 6)
            pygame.draw.rect(self.screen, color, rect)

    def _draw_legend(self, surf_w: int, surf_h: int) -> None:
        """Top-left legend explaining wire styles. Snaps to top-left with padding."""
        lx, ly = 20, 20
        line_h = 22
        rows = [
            ("Solid line + arrows", COLORS["text"], "actual flow"),
            ("Orange dashed line", (255, 165, 0), "EMS request (if overridden)"),
        ]
        w = 560
        h = len(rows) * line_h + 32
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        s.fill(COLORS["panel_bg"])
        self.screen.blit(s, (lx, ly))
        pygame.draw.rect(
            self.screen, COLORS["ems_border"], (lx, ly, w, h), width=2, border_radius=6
        )

        title = self.font.render("Legend", True, COLORS["text"])
        self.screen.blit(title, (lx + 10, ly + 6))

        y = ly + 26
        for label, color, desc in rows:
            # Color swatch
            pygame.draw.rect(
                self.screen, color, (lx + 10, y + 4, 20, 10), border_radius=2
            )
            text = self.font.render(f"{label}: {desc}", True, COLORS["text"])
            self.screen.blit(text, (lx + 36, y))
            y += line_h

    def _draw_info_overlay(self, surf_w: int, surf_h: int) -> None:
        """Small hint text at bottom-left."""
        hint = self.font.render(
            "Drag (LC)  |  Scroll (Mouse Wheel)  |  Change Speed  |  Pause to inspect",
            True,
            COLORS["text_dim"],
        )
        self.screen.blit(hint, (20, surf_h - hint.get_height() - 18))

    def _draw_alarm_overlays(self, surf_w: int, surf_h: int) -> None:
        if self.blackout_flash > 0:
            alpha = int(120 * (self.blackout_flash / 45))
            overlay = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)
            overlay.fill((*ALARM_COLORS["blackout"], alpha))
            self.screen.blit(overlay, (0, 0))
            text = self.big_font.render("BLACKOUT", True, (255, 255, 255))
            tx = (surf_w - text.get_width()) // 2
            ty = (surf_h - text.get_height()) // 2
            self.screen.blit(text, (tx, ty))
        elif self.bankrupt_flash > 0:
            alpha = int(120 * (self.bankrupt_flash / 45))
            overlay = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)
            overlay.fill((*ALARM_COLORS["bankrupt"], alpha))
            self.screen.blit(overlay, (0, 0))
            text = self.big_font.render("BANKRUPT", True, (0, 0, 0))
            tx = (surf_w - text.get_width()) // 2
            ty = (surf_h - text.get_height()) // 2
            self.screen.blit(text, (tx, ty))

    # ------------------------------------------------------------------
    # Data extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _to_float(value):
        """Safely convert a scalar or 0/1-dim numpy array to float."""
        if isinstance(value, np.ndarray):
            return float(value.item())
        return float(value)

    def _extract_requested(
        self, action: dict, name: str, comp: Any, out: dict
    ) -> float:
        """Extract the EMS-requested power/setpoint for a component."""
        if name not in action:
            return 0.0
        a = action[name]
        if comp.type == "generation":
            intensity = self._to_float(a.get("intensity", 0.0))
            # Clamp to [0,1] to match what the component will do
            intensity = max(0.0, min(1.0, intensity))
            # Get available_power from actual results to compute requested power equivalent
            comp_results = out.get("component_results", {}).get(name, {})
            avail = comp_results.get("available_power", 0.0)
            return intensity * self._to_float(avail)
        elif comp.type == "storage" or comp.type == "grid":
            return self._to_float(a.get("p_set", 0.0))
        return 0.0

    def _extract_actual(self, out: dict, name: str, comp: Any) -> float:
        """Extract the physically realized power for a component."""
        if comp.type == "grid":
            return self._to_float(out.get("grid_power", 0.0))
        comp_results = out.get("component_results", {})
        if name in comp_results:
            return self._to_float(comp_results[name].get("power", 0.0))
        return 0.0

    def _extract_soc(self, name: str) -> float:
        """Get current SOC for a battery component."""
        comp = self.components.get(name)
        if comp and hasattr(comp, "soc"):
            return float(comp.soc)
        return 0.0

    def _update_external_data(self, out: dict) -> None:
        obs = out.get("observation", {})
        price_val = obs.get("price")
        if isinstance(price_val, dict):
            self.price = float(price_val.get("price", 0.0))
        elif price_val is not None:
            self.price = float(price_val)

        for key in ("weather", "temperature", "cloud_cover", "wind_speed"):
            if key in obs:
                if isinstance(obs[key], dict):
                    self.weather.update(obs[key])
                else:
                    self.weather[key] = obs[key]

        # Also try top-level price if present in component_results
        for res in out.get("component_results", {}).values():
            if isinstance(res, dict) and "price" in res:
                self.price = float(res["price"])

    def _detect_curtailment(self, out: dict) -> set[str]:
        curtailed: set[str] = set()
        for name, res in out.get("component_results", {}).items():
            if not isinstance(res, dict):
                continue
            comp = self.components.get(name)
            if comp and comp.type == "generation":
                power = res.get("power", 0.0)
                avail = res.get("available_power", 0.0)
                if avail > 0 and power < avail - 0.1:
                    curtailed.add(name)
        return curtailed

    def _node_color(self, name: str) -> tuple:
        comp = self.components[name]
        if comp.type == "generation":
            # Distinguish solar vs wind if possible
            if "solar" in name.lower():
                return COLORS["solar"]
            if "wind" in name.lower():
                return COLORS["wind"]
            return COLORS["solar"]
        return self._type_colors.get(comp.type, COLORS["bus"])
