"""
Smooth drawing primitives for Pygame.

Pygame draws shapes without anti-aliasing, so rounded corners, icons and
arrowheads are drawn once at several times their size, scaled down and cached.
"""

import math
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import pygame

from app.src.env.rendering.palette import Color, mix

Rect = pygame.Rect

FONT_DIR = Path(__file__).parent / "assets"
_OVERSAMPLE = 4


# --- Text


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> pygame.font.Font:
    weight = "SemiBold" if bold else "Regular"
    return pygame.font.Font(str(FONT_DIR / f"Inter-{weight}.otf"), size)


@lru_cache(maxsize=2048)
def _text_sprite(text: str, size: int, bold: bool, color: Color) -> pygame.Surface:
    return font(size, bold).render(text, True, color)


@lru_cache(maxsize=2048)
def text_width(text: str, size: int, bold: bool = False) -> int:
    return font(size, bold).size(text)[0]


def draw_text(
    surface: pygame.Surface,
    text: str,
    pos: tuple[int, int],
    size: int,
    color: Color,
    bold: bool = False,
    align: str = "left",
    max_width: int | None = None,
) -> int:
    """
    Draw one line of text centered vertically on ``pos`` and return its width.

    Text wider than ``max_width`` ends in an ellipsis.
    """
    if max_width is not None and text_width(text, size, bold) > max_width:
        while text and text_width(text + "…", size, bold) > max_width:
            text = text[:-1]
        if not text:
            return 0
        text = text.rstrip() + "…"
    sprite = _text_sprite(text, size, bold, color)
    x, y = pos
    if align == "right":
        x -= sprite.get_width()
    elif align == "center":
        x -= sprite.get_width() // 2
    surface.blit(sprite, (x, y - sprite.get_height() // 2))
    return sprite.get_width()


# --- Shapes


@lru_cache(maxsize=512)
def _corners(radius: int, fill: Color, border: Color | None) -> pygame.Surface:
    """A rounded square of ``2 * radius`` pixels, cut into corners by ``rounded_rect``."""
    big = 2 * radius * _OVERSAMPLE
    # Start from the edge color, not black: scaling blends the hidden pixels in.
    tile = pygame.Surface((big, big), pygame.SRCALPHA)
    tile.fill((*(border or fill), 0))
    pygame.draw.rect(tile, border or fill, (0, 0, big, big), border_radius=big // 2)
    if border is not None:
        inner = big - 2 * _OVERSAMPLE
        pygame.draw.rect(
            tile,
            fill,
            (_OVERSAMPLE, _OVERSAMPLE, inner, inner),
            border_radius=inner // 2,
        )
    return pygame.transform.smoothscale(tile, (2 * radius, 2 * radius))


def rounded_rect(
    surface: pygame.Surface,
    rect: Rect,
    radius: int,
    fill: Color,
    border: Color | None = None,
) -> None:
    """Opaque rounded rectangle with an optional 1 px border."""
    if rect.w <= 0 or rect.h <= 0:
        return
    r = min(radius, rect.w // 2, rect.h // 2)
    if r < 1:
        surface.fill(fill, rect)
        return
    surface.fill(fill, (rect.x + r, rect.y, rect.w - 2 * r, rect.h))
    surface.fill(fill, (rect.x, rect.y + r, rect.w, rect.h - 2 * r))
    if border is not None:
        for y in (rect.y, rect.bottom - 1):
            surface.fill(border, (rect.x + r, y, rect.w - 2 * r, 1))
        for x in (rect.x, rect.right - 1):
            surface.fill(border, (x, rect.y + r, 1, rect.h - 2 * r))
    tile = _corners(r, fill, border)
    surface.blit(tile, rect.topleft, (0, 0, r, r))
    surface.blit(tile, (rect.right - r, rect.y), (r, 0, r, r))
    surface.blit(tile, (rect.x, rect.bottom - r), (0, r, r, r))
    surface.blit(tile, (rect.right - r, rect.bottom - r), (r, r, r, r))


@lru_cache(maxsize=16)
def _hatch_tile(size: int, color: Color, background: Color) -> pygame.Surface:
    big = size * _OVERSAMPLE
    tile = pygame.Surface((big, big))
    tile.fill(background)
    for shift in (-big, 0, big):
        pygame.draw.polygon(
            tile,
            color,
            [
                (shift, big),
                (shift + big // 2, big),
                (shift + big + big // 2, 0),
                (shift + big, 0),
            ],
        )
    return pygame.transform.smoothscale(tile, (size, size))


def hatched_rect(
    surface: pygame.Surface, rect: Rect, size: int, color: Color, background: Color
) -> None:
    """Diagonal stripes, used for power that is missing."""
    if rect.w <= 0 or rect.h <= 0:
        return
    tile = _hatch_tile(size, color, background)
    previous = surface.get_clip()
    surface.set_clip(rect.clip(previous))
    for x in range(rect.left, rect.right, size):
        for y in range(rect.top, rect.bottom, size):
            surface.blit(tile, (x, y))
    surface.set_clip(previous)


@lru_cache(maxsize=256)
def arrowhead(width: int, height: int, color: Color, up: bool) -> pygame.Surface:
    """Chevron that points along a feeder."""
    w, h = width * _OVERSAMPLE, height * _OVERSAMPLE
    sprite = pygame.Surface((w, h), pygame.SRCALPHA)
    sprite.fill((*color, 0))
    notch = h * 0.45
    points = [
        (0, 0),
        (w / 2, notch),
        (w, 0),
        (w, h - notch),
        (w / 2, h),
        (0, h - notch),
    ]
    if up:
        points = [(x, h - y) for x, y in points]
    pygame.draw.polygon(sprite, color, points)
    return pygame.transform.smoothscale(sprite, (width, height))


def polyline(
    size: tuple[int, int],
    points: list[tuple[float, float]],
    color: Color,
    width: int,
    floor: list[tuple[float, float]] | None = None,
    fill_alpha: int = 60,
) -> pygame.Surface:
    """Smooth line on a transparent surface, with the area down to ``floor`` filled."""
    s = 3
    big = pygame.Surface((size[0] * s, size[1] * s), pygame.SRCALPHA)
    big.fill((*color, 0))
    scaled = [(x * s, y * s) for x, y in points]
    if len(scaled) > 1:
        if floor is not None:
            below = [(x * s, y * s) for x, y in reversed(floor)]
            pygame.draw.polygon(big, (*color, fill_alpha), [*scaled, *below])
        if width > 0:
            for a, b in pairwise(scaled):
                pygame.draw.line(big, color, a, b, width * s)
                pygame.draw.circle(big, color, b, width * s / 2)
    return pygame.transform.smoothscale(big, size)


# --- Icons


@lru_cache(maxsize=64)
def icon(kind: str, size: int, color: Color) -> pygame.Surface:
    s = size * _OVERSAMPLE
    sprite = pygame.Surface((s, s), pygame.SRCALPHA)
    sprite.fill((*color, 0))
    _ICONS[kind](sprite, s, color)
    return pygame.transform.smoothscale(sprite, (size, size))


def _polar(center: float, radius: float, degrees: float) -> tuple[float, float]:
    angle = math.radians(degrees)
    return center + radius * math.cos(angle), center + radius * math.sin(angle)


def _sun(surface: pygame.Surface, s: int, color: Color) -> None:
    c = s / 2
    pygame.draw.circle(surface, color, (c, c), s * 0.21)
    for k in range(8):
        a, b = _polar(c, s * 0.32, k * 45), _polar(c, s * 0.46, k * 45)
        pygame.draw.line(surface, color, a, b, round(s * 0.08))


def _turbine(surface: pygame.Surface, s: int, color: Color) -> None:
    hub = (s * 0.5, s * 0.4)
    pygame.draw.polygon(
        surface,
        color,
        [(s * 0.47, s * 0.4), (s * 0.53, s * 0.4), (s * 0.57, s), (s * 0.43, s)],
    )
    for k in range(3):
        angle = math.radians(-90 + k * 120)
        along = (math.cos(angle), math.sin(angle))
        side = (-along[1], along[0])
        pygame.draw.polygon(
            surface,
            color,
            [
                (
                    hub[0] + side[0] * s * w + along[0] * s * d,
                    hub[1] + side[1] * s * w + along[1] * s * d,
                )
                for d, w in ((0, -0.03), (0.12, -0.08), (0.4, 0), (0, 0.03))
            ],
        )
    pygame.draw.circle(surface, color, hub, s * 0.07)


def _battery(surface: pygame.Surface, s: int, color: Color) -> None:
    line = round(s * 0.09)
    pygame.draw.rect(
        surface, color, (s * 0.04, s * 0.26, s * 0.8, s * 0.48), line, round(s * 0.12)
    )
    pygame.draw.rect(
        surface, color, (s * 0.86, s * 0.4, s * 0.1, s * 0.2), border_radius=line // 2
    )
    pygame.draw.rect(surface, color, (s * 0.18, s * 0.4, s * 0.34, s * 0.2))


def _pylon(surface: pygame.Surface, s: int, color: Color) -> None:
    line = round(s * 0.08)
    for a, b in (
        ((0.5, 0.04), (0.24, 0.96)),
        ((0.5, 0.04), (0.76, 0.96)),
        ((0.14, 0.32), (0.86, 0.32)),
        ((0.22, 0.54), (0.78, 0.54)),
        ((0.36, 0.54), (0.74, 0.92)),
        ((0.64, 0.54), (0.26, 0.92)),
    ):
        pygame.draw.line(
            surface, color, (a[0] * s, a[1] * s), (b[0] * s, b[1] * s), line
        )


def _house(surface: pygame.Surface, s: int, color: Color) -> None:
    pygame.draw.polygon(
        surface, color, [(s * 0.5, s * 0.08), (s * 0.96, s * 0.5), (s * 0.04, s * 0.5)]
    )
    pygame.draw.rect(surface, color, (s * 0.17, s * 0.48, s * 0.66, s * 0.44))
    pygame.draw.rect(surface, (*color, 0), (s * 0.41, s * 0.62, s * 0.18, s * 0.3))


def _play(surface: pygame.Surface, s: int, color: Color) -> None:
    pygame.draw.polygon(
        surface,
        color,
        [(s * 0.24, s * 0.14), (s * 0.86, s * 0.5), (s * 0.24, s * 0.86)],
    )


def _pause(surface: pygame.Surface, s: int, color: Color) -> None:
    for x in (0.2, 0.58):
        pygame.draw.rect(
            surface,
            color,
            (s * x, s * 0.14, s * 0.22, s * 0.72),
            border_radius=round(s * 0.05),
        )


def _next(surface: pygame.Surface, s: int, color: Color) -> None:
    pygame.draw.polygon(
        surface,
        color,
        [(s * 0.16, s * 0.16), (s * 0.68, s * 0.5), (s * 0.16, s * 0.84)],
    )
    pygame.draw.rect(surface, color, (s * 0.7, s * 0.16, s * 0.14, s * 0.68))


_ICONS = {
    "solar": _sun,
    "wind": _turbine,
    "battery": _battery,
    "grid": _pylon,
    "load": _house,
    "play": _play,
    "pause": _pause,
    "next": _next,
}


def meter(
    surface: pygame.Surface,
    rect: Rect,
    share: float,
    color: Color,
    track: Color,
    ghost: float | None = None,
    tick: float | None = None,
    tick_color: Color | None = None,
) -> None:
    """Thin progress bar with an optional paler share behind it and a limit tick."""
    r = rect.h // 2
    rounded_rect(surface, rect, r, track)
    for value, fill in ((ghost, mix(track, color, 0.45)), (share, color)):
        if value is not None and value > 0.004:
            w = max(rect.h, round(rect.w * min(1.0, value)))
            rounded_rect(surface, Rect(rect.x, rect.y, w, rect.h), r, fill)
    if tick is not None:
        x = rect.x + round(rect.w * tick)
        surface.fill(tick_color or color, (x, rect.y - 2, 2, rect.h + 4))
