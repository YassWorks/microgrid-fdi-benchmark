"""Unit tests for the microgrid rendering module.

These tests verify layout math, data extraction, widget logic, and
animation helpers without requiring an actual display server.
"""

from unittest.mock import MagicMock

import numpy as np
import pygame
import pytest

# Initialize pygame once before any tests that need fonts/surfaces.
pygame.init()

from app.src.env.rendering.animator import (
    FlowState,
    draw_dashed_line,
    draw_flow_arrow,
    draw_flow_arrows,
)
from app.src.env.rendering.layout import RadialLayout
from app.src.env.rendering.renderer import MicrogridRenderer
from app.src.env.rendering.widgets import PauseButton, SpeedSlider

# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def mock_components():
    """Minimal mock components dict mirroring the real config structure."""
    solar = MagicMock()
    solar.type = "generation"
    wind = MagicMock()
    wind.type = "generation"
    battery = MagicMock()
    battery.type = "storage"
    battery.max_charge_kw = 20.0
    battery.max_discharge_kw = 20.0
    battery.soc = 0.5
    load = MagicMock()
    load.type = "load"
    grid = MagicMock()
    grid.type = "grid"
    price = MagicMock()
    price.type = "external"
    weather = MagicMock()
    weather.type = "external"
    return {
        "solar_1": solar,
        "wind_1": wind,
        "battery_1": battery,
        "load_1": load,
        "grid": grid,
        "price": price,
        "weather": weather,
    }


@pytest.fixture
def layout(mock_components):
    return RadialLayout(mock_components)


@pytest.fixture
def renderer_rgb(mock_components):
    """Renderer in rgb_array mode (no display server required)."""
    return MicrogridRenderer(mock_components, render_mode="rgb_array")


# ------------------------------------------------------------------
# Layout Engine
# ------------------------------------------------------------------


def test_layout_positions_all_physical_components(layout):
    physical = ["solar_1", "wind_1", "battery_1", "load_1", "grid"]
    for name in physical:
        assert name in layout.positions, f"{name} should have a position"
        assert layout.positions[name] != layout.center, (
            "component should not be at center"
        )


def test_layout_center_camera(layout):
    layout.set_viewport((1280, 720))
    layout.center_camera()
    bx, by = layout.bus_pos
    ox, oy = layout.camera_offset
    # Bus should end up at center of viewport
    assert ox == bx - 640
    assert oy == by - 360


def test_layout_excludes_external_components(layout):
    assert "price" not in layout.positions
    assert "weather" not in layout.positions


def test_layout_no_overlaps(layout):
    """All node rects should be separated by at least 1 pixel."""
    rects = []
    for name in layout.positions:
        rect = layout.get_node_rect(name)
        if rect is not None:
            rects.append((name, rect))

    for i, (name_a, rect_a) in enumerate(rects):
        for name_b, rect_b in rects[i + 1 :]:
            # Check AABB overlap
            overlap_x = (
                rect_a[0] < rect_b[0] + rect_b[2] and rect_a[0] + rect_a[2] > rect_b[0]
            )
            overlap_y = (
                rect_a[1] < rect_b[1] + rect_b[3] and rect_a[1] + rect_a[3] > rect_b[1]
            )
            assert not (overlap_x and overlap_y), f"{name_a} overlaps {name_b}"


def test_layout_pan(layout):
    ox, oy = layout.camera_offset
    layout.pan(100, -50)
    assert layout.camera_offset == (ox + 100, oy - 50)


def test_layout_world_to_screen(layout):
    layout.pan(50, 50)
    world = (1000, 1000)
    screen = layout.world_to_screen(world)
    assert screen == (950, 950)


def test_layout_zoom_keeps_mouse_stable(layout):
    """Zooming in/out should keep the world point under the cursor stable."""
    layout.set_viewport((1000, 600))
    layout.center_camera()
    mouse_screen = (500, 300)  # center of viewport

    # World point under mouse before zoom
    world_before = layout.screen_to_world(mouse_screen)

    layout.apply_zoom(1.5, mouse_screen)
    world_after = layout.screen_to_world(mouse_screen)

    assert world_after == world_before


def test_layout_radius_scales_with_n(mock_components):
    """Radius must grow with more components to prevent overlap."""
    few = {
        k: v
        for k, v in mock_components.items()
        if k in ("solar_1", "battery_1", "load_1", "grid", "price", "weather")
    }
    many = {k: v for k, v in mock_components.items()}
    layout_few = RadialLayout(few)
    layout_many = RadialLayout(many)
    # More physical components -> larger or equal radius
    n_few = len([c for c in few.values() if c.type != "external"])
    n_many = len([c for c in many.values() if c.type != "external"])
    if n_many > n_few:
        assert layout_many.radius >= layout_few.radius


# ------------------------------------------------------------------
# Flow Animation
# ------------------------------------------------------------------


def test_flow_state_update():
    state = FlowState("solar_1", "generation")
    state.update(requested=80.0, actual=55.0)
    assert state.requested_power == 80.0
    assert state.actual_power == 55.0


def test_flow_state_zero_power_no_dots():
    """When actual power is near zero, draw_flow_dots should be a no-op."""
    state = FlowState("battery_1", "storage")
    state.update(requested=0.0, actual=0.0)
    # Just verify it doesn't crash when rendered with zero power
    surf = pygame.Surface((100, 100))
    state.draw_wire(surf, (50, 50), (80, 80), phase=0.0, type_color=(0, 0, 0))


def test_draw_dashed_line_no_crash():
    surf = pygame.Surface((100, 100))
    draw_dashed_line(surf, (255, 0, 0), (10, 10), (90, 90), dash_length=5, gap_length=3)


def test_draw_flow_arrow_no_crash():
    surf = pygame.Surface((100, 100))
    draw_flow_arrow(surf, (50, 50), (1.0, 0.0), (255, 255, 255), size=10)


def test_draw_flow_arrows_no_crash():
    surf = pygame.Surface((100, 100))
    draw_flow_arrows(surf, (10, 10), (90, 90), power=10.0, phase=5.0, color=(255, 0, 0))


# ------------------------------------------------------------------
# Widgets
# ------------------------------------------------------------------


def test_speed_slider_presets():
    font = pygame.font.SysFont("monospace", 14)
    slider = SpeedSlider((0, 0, 300, 30), font)
    assert slider.current_preset == 1.0
    assert slider.get_step_delay_ms() == 500.0


def test_speed_slider_click_changes_preset():
    font = pygame.font.SysFont("monospace", 14)
    slider = SpeedSlider((0, 0, 300, 30), font)
    # Click in the middle (should select 1x or nearby)
    result = slider.handle_click((150, 15))
    assert result is True
    # Verify something changed or stayed valid
    assert slider.current_preset in SpeedSlider.PRESETS


def test_speed_slider_delay_calculation():
    font = pygame.font.SysFont("monospace", 14)
    slider = SpeedSlider((0, 0, 300, 30), font)
    # Force to 1x
    slider.selected_index = 2
    assert slider.current_preset == 1.0
    assert slider.get_step_delay_ms() == 500.0
    # Force to 2x
    slider.selected_index = 3
    assert slider.get_step_delay_ms() == 250.0
    # Force to max
    slider.selected_index = 5
    assert slider.get_step_delay_ms() == 0.0


def test_pause_button_toggle():
    font = pygame.font.SysFont("monospace", 14)
    btn = PauseButton((0, 0, 80, 30), font)
    assert btn.paused is False
    btn.toggle()
    assert btn.paused is True


def test_pause_button_click():
    font = pygame.font.SysFont("monospace", 14)
    btn = PauseButton((0, 0, 80, 30), font)
    assert btn.handle_click((10, 10)) is True
    assert btn.paused is True
    assert btn.handle_click((10, 10)) is True
    assert btn.paused is False


def test_pause_button_click_outside():
    font = pygame.font.SysFont("monospace", 14)
    btn = PauseButton((0, 0, 80, 30), font)
    assert btn.handle_click((200, 200)) is False
    assert btn.paused is False


# ------------------------------------------------------------------
# Renderer Data Extraction
# ------------------------------------------------------------------


def test_to_float_scalar():
    assert MicrogridRenderer._to_float(3.14) == pytest.approx(3.14)


def test_to_float_zero_dim_array():
    arr = np.array(3.14)
    assert MicrogridRenderer._to_float(arr) == pytest.approx(3.14)


def test_to_float_one_dim_array():
    """This is the exact bug that was reported: shape (1,) arrays."""
    arr = np.array([3.14])
    assert MicrogridRenderer._to_float(arr) == pytest.approx(3.14)


def test_extract_requested_generation_with_numpy_array(renderer_rgb, mock_components):
    """EMS actions use Box spaces which return shape-(1,) arrays."""
    action = {"solar_1": {"intensity": np.array([0.8], dtype=np.float32)}}
    out = {"component_results": {"solar_1": {"available_power": 100.0, "power": 80.0}}}
    req = renderer_rgb._extract_requested(
        action, "solar_1", mock_components["solar_1"], out
    )
    assert req == pytest.approx(80.0)


def test_extract_requested_storage_with_numpy_array(renderer_rgb, mock_components):
    action = {"battery_1": {"p_set": np.array([-15.0], dtype=np.float32)}}
    out = {"component_results": {}}
    req = renderer_rgb._extract_requested(
        action, "battery_1", mock_components["battery_1"], out
    )
    assert req == pytest.approx(-15.0)


def test_extract_requested_grid_with_numpy_array(renderer_rgb, mock_components):
    action = {"grid": {"p_set": np.array([50.0], dtype=np.float32)}}
    out = {"component_results": {}}
    req = renderer_rgb._extract_requested(action, "grid", mock_components["grid"], out)
    assert req == pytest.approx(50.0)


def test_extract_actual_grid(renderer_rgb):
    out = {"grid_power": 42.0}
    actual = renderer_rgb._extract_actual(out, "grid", MagicMock(type="grid"))
    assert actual == pytest.approx(42.0)


def test_extract_actual_component(renderer_rgb):
    out = {"component_results": {"load_1": {"power": 25.0}}}
    actual = renderer_rgb._extract_actual(out, "load_1", MagicMock(type="load"))
    assert actual == pytest.approx(25.0)


def test_update_external_data_price(renderer_rgb):
    renderer_rgb._update_external_data({"price": 0.35})
    assert renderer_rgb.price == pytest.approx(0.35)


def test_update_external_data_weather(renderer_rgb):
    out = {
        "observation": {
            "weather": {
                "cloud_cover": np.array([0.3], dtype=np.float32),
                "wind_speed": np.array([8.0], dtype=np.float32),
            }
        }
    }
    renderer_rgb._update_external_data(out)
    assert renderer_rgb.weather["cloud_cover"] == pytest.approx(0.3)
    assert renderer_rgb.weather["wind_speed"] == pytest.approx(8.0)


def test_detect_curtailment(renderer_rgb, mock_components):
    out = {
        "component_results": {
            "solar_1": {"power": 50.0, "available_power": 100.0},
            "wind_1": {"power": 30.0, "available_power": 30.0},
        }
    }
    curtailed = renderer_rgb._detect_curtailment(out)
    assert "solar_1" in curtailed
    assert "wind_1" not in curtailed


def test_detect_no_curtailment(renderer_rgb):
    out = {
        "component_results": {
            "solar_1": {"power": 100.0, "available_power": 100.0},
        }
    }
    curtailed = renderer_rgb._detect_curtailment(out)
    assert len(curtailed) == 0


# ------------------------------------------------------------------
# End-to-end smoke
# ------------------------------------------------------------------


def test_renderer_rgb_array_mode(mock_components):
    """Renderer can produce a frame in rgb_array mode without a display."""
    renderer = MicrogridRenderer(mock_components, render_mode="rgb_array")
    action = {
        "solar_1": {"intensity": np.array([1.0])},
        "wind_1": {"intensity": np.array([1.0])},
        "battery_1": {"p_set": np.array([0.0])},
        "grid": {"p_set": np.array([0.0])},
    }
    out = {
        "grid_power": 0.0,
        "blackout": 0.0,
        "component_results": {
            "solar_1": {"power": 50.0, "available_power": 50.0},
            "wind_1": {"power": 30.0, "available_power": 30.0},
            "battery_1": {"power": 0.0, "soc": 0.5},
            "load_1": {"power": 80.0},
        },
        "observation": {
            "price": {"price": 0.2},
            "weather": {"temperature": 20.0, "cloud_cover": 0.1, "wind_speed": 5.0},
        },
    }
    renderer.update(action, out, time=12)
    assert renderer.time == 12
    frame = renderer.render()
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (900, 1500, 3)
    renderer.close()


def test_renderer_close_idempotent(mock_components):
    renderer = MicrogridRenderer(mock_components, render_mode="rgb_array")
    renderer.close()


def test_live_screenshot_saves_a_frame(config, tmp_path):
    from app.scripts.live_screenshot import save_frame

    out = tmp_path / "frame.png"
    save_frame(config, "mpc", hour=2, seed=0, out=out)
    assert pygame.image.load(str(out)).get_size() == (1500, 900)
