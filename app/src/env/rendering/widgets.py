"""UI widgets for the microgrid renderer."""

from typing import ClassVar

import pygame

from app.src.env.rendering.palette import COLORS


class SpeedSlider:
    """Discrete speed slider with clickable preset segments."""

    PRESETS: ClassVar[list[float | str]] = [0.25, 0.5, 1.0, 2.0, 4.0, "max"]
    LABELS: ClassVar[list[str]] = ["0.25x", "0.5x", "1x", "2x", "4x", "MAX"]

    def __init__(
        self,
        rect: tuple[int, int, int, int],
        font: pygame.font.Font,
    ):
        self.x, self.y, self.w, self.h = rect
        self.font = font
        self.selected_index = 2  # default 1x
        self.segment_w = self.w // len(self.PRESETS)

    @property
    def current_preset(self) -> float | str:
        return self.PRESETS[self.selected_index]

    def get_step_delay_ms(self) -> float:
        """Return delay between steps based on current preset.

        'max' returns 0 (no delay).  Smaller multipliers = longer delays.
        """
        preset = self.current_preset
        if preset == "max":
            return 0.0
        base_delay = 500.0  # ms at 1x
        return base_delay / float(preset)

    def handle_click(self, pos: tuple[int, int]) -> bool:
        """Check if click is inside the slider and update selection."""
        mx, my = pos
        if not (self.x <= mx <= self.x + self.w and self.y <= my <= self.y + self.h):
            return False
        idx = (mx - self.x) // self.segment_w
        idx = max(0, min(idx, len(self.PRESETS) - 1))
        self.selected_index = idx
        return True

    def draw(self, surface: pygame.Surface) -> None:
        # Background
        pygame.draw.rect(
            surface, COLORS["ems_bg"], (self.x, self.y, self.w, self.h), border_radius=6
        )
        pygame.draw.rect(
            surface,
            COLORS["ems_border"],
            (self.x, self.y, self.w, self.h),
            width=2,
            border_radius=6,
        )
        for i, label in enumerate(self.LABELS):
            sx = self.x + i * self.segment_w
            color = COLORS["text"] if i == self.selected_index else COLORS["text_dim"]
            bg = (80, 80, 110) if i == self.selected_index else (0, 0, 0, 0)
            if i == self.selected_index:
                pygame.draw.rect(
                    surface,
                    bg,
                    (sx + 2, self.y + 2, self.segment_w - 4, self.h - 4),
                    border_radius=4,
                )
            text = self.font.render(label, True, color)
            tx = sx + (self.segment_w - text.get_width()) // 2
            ty = self.y + (self.h - text.get_height()) // 2
            surface.blit(text, (tx, ty))


class PauseButton:
    def __init__(
        self,
        rect: tuple[int, int, int, int],
        font: pygame.font.Font,
    ):
        self.x, self.y, self.w, self.h = rect
        self.font = font
        self.paused = False

    def toggle(self) -> None:
        self.paused = not self.paused

    def handle_click(self, pos: tuple[int, int]) -> bool:
        mx, my = pos
        if self.x <= mx <= self.x + self.w and self.y <= my <= self.y + self.h:
            self.toggle()
            return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        color = (100, 100, 130) if self.paused else (70, 70, 95)
        pygame.draw.rect(
            surface, color, (self.x, self.y, self.w, self.h), border_radius=6
        )
        pygame.draw.rect(
            surface,
            COLORS["ems_border"],
            (self.x, self.y, self.w, self.h),
            width=2,
            border_radius=6,
        )
        label = "> PLAY" if self.paused else "|| PAUSE"
        text = self.font.render(label, True, COLORS["text"])
        tx = self.x + (self.w - text.get_width()) // 2
        ty = self.y + (self.h - text.get_height()) // 2
        surface.blit(text, (tx, ty))


class PanHandler:
    """Tracks left-mouse drag to pan a layout camera."""

    def __init__(self, layout):
        self.layout = layout
        self.dragging = False
        self.last_pos: tuple[int, int] | None = None

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.dragging = True
            self.last_pos = event.pos
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
            self.last_pos = None
            return True
        if (
            event.type == pygame.MOUSEMOTION
            and self.dragging
            and self.last_pos is not None
        ):
            # Convert both positions to world space so panning is correct at any zoom
            world_old = self.layout.screen_to_world(self.last_pos)
            world_new = self.layout.screen_to_world(event.pos)
            dx = world_old[0] - world_new[0]
            dy = world_old[1] - world_new[1]
            self.layout.pan(int(dx), int(dy))
            self.last_pos = event.pos
            return True
        if event.type == pygame.MOUSEWHEEL:
            factor = 1.1 if event.y > 0 else 0.9
            self.layout.apply_zoom(factor, pygame.mouse.get_pos())
            return True
        return False
