"""Radial layout engine with virtual canvas, panning, and zoom."""

import math
from typing import Any


class RadialLayout:
    """Places components around a central bus on a large virtual canvas.

    The radius auto-scales with the number of physical components so that
    angular separation is always sufficient to prevent overlap. The caller
    can pan the camera by adjusting ``camera_offset`` and zoom via ``zoom``.
    """

    def __init__(
        self,
        components: dict[str, Any],
        viewport_size: tuple[int, int] = (1500, 900),
        virtual_size: tuple[int, int] = (4000, 4000),
        node_width: int = 200,
        node_height: int = 140,
        min_radius: int = 360,
        margin_per_node: int = 70,
        zoom: float = 1.0,
    ):
        self.components = components
        self.viewport_w, self.viewport_h = viewport_size
        self.virtual_w, self.virtual_h = virtual_size
        self.center = (self.virtual_w // 2, self.virtual_h // 2)
        self.node_w = node_width
        self.node_h = node_height
        self.zoom = zoom

        # Physical components only (exclude external data)
        self.physical = [
            name for name, comp in components.items() if comp.type != "external"
        ]
        self.n = len(self.physical)

        # Auto-scale radius: arc length between nodes must exceed node footprint
        circumference_needed = self.n * (self.node_w + margin_per_node * 2)
        self.radius = max(min_radius, int(circumference_needed / (2 * math.pi)))

        # Pre-compute node centers (world coords)
        self.positions: dict[str, tuple[int, int]] = {}
        if self.n > 0:
            angle_step = 2 * math.pi / self.n
            start_angle = -math.pi / 2  # start at top
            cx, cy = self.center
            for i, name in enumerate(self.physical):
                angle = start_angle + i * angle_step
                x = int(cx + self.radius * math.cos(angle))
                y = int(cy + self.radius * math.sin(angle))
                self.positions[name] = (x, y)

        # Bus position
        self.bus_pos = self.center

        # Camera offset (for panning) — starts at (0,0); call center_camera()
        self.camera_offset: tuple[int, int] = (0, 0)

    def set_viewport(self, size: tuple[int, int]) -> None:
        """Update viewport dimensions (e.g. on window resize)."""
        self.viewport_w, self.viewport_h = size

    def center_camera(self) -> None:
        """Set camera offset so the bus is centered in the current viewport."""
        bx, by = self.bus_pos
        self.camera_offset = (
            bx - self.viewport_w // 2,
            by - self.viewport_h // 2,
        )

    def world_to_screen(self, pos: tuple[int, int]) -> tuple[int, int]:
        """Convert a world coordinate to screen coordinate (zoom-aware)."""
        ox, oy = self.camera_offset
        vx = self.viewport_w // 2
        vy = self.viewport_h // 2
        wx, wy = pos
        sx = (wx - ox - vx) * self.zoom + vx
        sy = (wy - oy - vy) * self.zoom + vy
        return (int(sx), int(sy))

    def screen_to_world(self, pos: tuple[int, int]) -> tuple[int, int]:
        """Convert a screen coordinate to world coordinate (zoom-aware)."""
        ox, oy = self.camera_offset
        vx = self.viewport_w // 2
        vy = self.viewport_h // 2
        sx, sy = pos
        wx = (sx - vx) / self.zoom + ox + vx
        wy = (sy - vy) / self.zoom + oy + vy
        return (int(wx), int(wy))

    def pan(self, dx: int, dy: int) -> None:
        """Pan the camera by a world-space delta."""
        ox, oy = self.camera_offset
        self.camera_offset = (ox + dx, oy + dy)

    def apply_zoom(self, factor: float, screen_pos: tuple[int, int]) -> None:
        """Zoom in/out keeping the point under the mouse stable.

        ``factor`` > 1.0 zooms in, < 1.0 zooms out.
        """
        mx, my = screen_pos
        vx = self.viewport_w // 2
        vy = self.viewport_h // 2

        # World point under mouse before zoom
        wx = (mx - vx) / self.zoom + self.camera_offset[0] + vx
        wy = (my - vy) / self.zoom + self.camera_offset[1] + vy

        self.zoom *= factor
        self.zoom = max(0.3, min(3.0, self.zoom))

        # After zoom, adjust offset so the same world point stays under mouse
        new_ox = wx - vx - (mx - vx) / self.zoom
        new_oy = wy - vy - (my - vy) / self.zoom
        self.camera_offset = (int(new_ox), int(new_oy))

    def get_node_rect(self, name: str) -> tuple[int, int, int, int] | None:
        """Return (x, y, w, h) in screen coords for a component node."""
        if name not in self.positions:
            return None
        wx, wy = self.positions[name]
        sx, sy = self.world_to_screen((wx, wy))
        w = int(self.node_w * self.zoom)
        h = int(self.node_h * self.zoom)
        return (
            sx - w // 2,
            sy - h // 2,
            w,
            h,
        )

    def get_bus_rect(self, bus_size: int = 80) -> tuple[int, int, int, int]:
        """Return (x, y, w, h) in screen coords for the bus node."""
        sx, sy = self.world_to_screen(self.bus_pos)
        s = int(bus_size * self.zoom)
        return (
            sx - s // 2,
            sy - s // 2,
            s,
            s,
        )
