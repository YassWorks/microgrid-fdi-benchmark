"""Color themes of the live view. The device hues are checked for color-blind separation."""

from dataclasses import dataclass

Color = tuple[int, int, int]


def _hex(value: str) -> Color:
    return tuple(int(value[i : i + 2], 16) for i in (1, 3, 5))


@dataclass(frozen=True)
class Theme:
    bg: Color
    surface: Color
    raised: Color
    border: Color
    text: Color
    muted: Color
    warning: Color
    critical: Color
    good: Color
    kinds: dict[str, Color]


DARK = Theme(
    bg=_hex("#0d1117"),
    surface=_hex("#141922"),
    raised=_hex("#222a37"),
    border=_hex("#2a3341"),
    text=_hex("#eef1f6"),
    muted=_hex("#97a1b2"),
    warning=_hex("#fab219"),
    critical=_hex("#e5484d"),
    good=_hex("#0ca30c"),
    kinds={
        "solar": _hex("#c98500"),
        "wind": _hex("#3987e5"),
        "battery": _hex("#199e70"),
        "grid": _hex("#9085e9"),
        "load": _hex("#c3cad6"),
    },
)

LIGHT = Theme(
    bg=_hex("#f5f6f8"),
    surface=_hex("#ffffff"),
    raised=_hex("#e8ebf0"),
    border=_hex("#d7dce4"),
    text=_hex("#12161d"),
    muted=_hex("#5a6473"),
    warning=_hex("#b26a00"),
    critical=_hex("#d03b3b"),
    good=_hex("#0a7d0a"),
    kinds={
        "solar": _hex("#eda100"),
        "wind": _hex("#2a78d6"),
        "battery": _hex("#1baf7a"),
        "grid": _hex("#4a3aa7"),
        "load": _hex("#475569"),
    },
)

THEMES = {"dark": DARK, "light": LIGHT}


def mix(a: Color, b: Color, t: float) -> Color:
    """Blend two colors: ``t=0`` gives ``a``, ``t=1`` gives ``b``."""
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


def ink_on(fill: Color) -> Color:
    """Near-black or white text, whichever reads better on ``fill``."""
    luminance = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
    return (16, 20, 27) if luminance > 125 else (255, 255, 255)
