"""Tests of the live view: the numbers it shows, the layout and the controls. No display needed."""

import os
import time
from dataclasses import replace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest
from PIL import Image

from app.src.env.rendering.diagram import (
    compute_geometry,
    nice_ceiling,
    strip_segments,
    tick_count,
)
from app.src.env.rendering.layout import compute_layout
from app.src.env.rendering.palette import DARK, THEMES, contrast, ink_on
from app.src.env.rendering.panels import status
from app.src.env.rendering.snapshot import build_snapshot
from app.src.env.rendering.widgets import Playback, draw_controls
from app.src.factory import build_attacker, build_env, describe_run

SIZES = [(1500, 900), (900, 1000), (1000, 640), (640, 560), (2560, 1440)]
UPRIGHT = [(1080, 1920), (1440, 2560), (1200, 1600), (768, 1024), (540, 960)]
SIZES += [*UPRIGHT, (390, 844), (360, 640)]


def max_import(env) -> dict:
    """Charge every battery at full power, which overloads the grid connection."""
    return {
        name: {"p_set": -comp.max_charge_kw}
        for name, comp in env.system.components.items()
        if comp.type == "storage"
    }


def max_export(env) -> dict:
    return {
        name: {"p_set": comp.max_discharge_kw}
        for name, comp in env.system.components.items()
        if comp.type == "storage"
    }


@pytest.fixture
def make_env(config):
    envs = []

    def make(mode="rgb_array", attack=None, **options):
        env = build_env(
            config,
            attacker=build_attacker(attack),
            render_mode=mode,
            render_options=options,
        )
        env.reset(seed=0)
        envs.append(env)
        return env

    yield make
    for env in envs:
        env.close()


# --- Snapshot


@pytest.mark.parametrize("policy", [max_import, max_export, lambda env: {}])
def test_sources_and_unserved_load_equal_sinks(make_env, policy):
    env = make_env()
    for _ in range(30):
        *_, out = env.step(policy(env))
        s = env.renderer.snapshot
        supply = sum(s.sources.values()) + s.unserved
        assert supply == pytest.approx(sum(s.sinks.values()), abs=1e-6)
        assert s.demand == pytest.approx(out["load_demand"])
        assert s.renewables == pytest.approx(out["generation"])


def test_grid_import_feeds_the_bus_and_export_draws_from_it(make_env):
    env = make_env()
    env.step(max_import(env))
    s = env.renderer.snapshot
    assert s.grid_power > 0
    assert s.sources["grid"] == s.grid_power
    assert s.sinks["grid"] == 0
    env.reset(seed=0)
    env.step(max_export(env))
    s = env.renderer.snapshot
    assert s.grid_power < 0
    assert s.sources["grid"] == 0


def test_snapshot_hour_is_the_dispatched_hour(make_env):
    env = make_env()
    env.step({})
    assert env.renderer.snapshot.hour == 0
    env.step({})
    assert env.renderer.snapshot.hour == 1


def test_readings_are_the_ones_the_action_was_based_on(make_env):
    env = make_env(attack={"type": "bias", "mode": "optimistic", "epsilon": 0.1})
    *_, out = env.step({})
    s = env.renderer.snapshot
    demand = s.readings[0]
    assert demand.real == pytest.approx(out["load_demand"])
    assert demand.error == pytest.approx(-0.1, abs=1e-4)
    assert s.worst_error == pytest.approx(0.1, abs=1e-4)


def test_no_attack_shows_no_error(make_env):
    env = make_env()
    env.step({})
    assert env.renderer.snapshot.worst_error == 0


def test_numpy_setpoints_and_overridden_request(make_env):
    env = make_env()
    battery = env.system.components["battery_1"]
    battery.soc = battery.min_discharge_soc
    env.step({"battery_1": {"p_set": np.array([50.0], dtype=np.float32)}})
    device = next(d for d in env.renderer.snapshot.devices if d.name == "Battery 1")
    assert device.requested == pytest.approx(50.0)
    assert device.idle
    assert device.overridden


def test_export_curtailment_is_shared_between_generators(make_env):
    env = make_env()
    components = env.system.components
    results = {}
    for name, comp in components.items():
        if comp.type == "generation":
            results[name] = {"power": 40.0, "available_power": 40.0}
        elif comp.type == "storage":
            results[name] = {"power": 0.0, "soc": 0.5}
        elif comp.type == "load":
            results[name] = {"power": 20.0}
    out = {
        "component_results": results,
        "grid_power": -100.0,
        "curtailed_kwh": 20.0,
        "spilled_kwh": 0.0,
        "unserved_kwh": 0.0,
        "price": 0.2,
        "energy_cost": 0.0,
        "grid_fee": 0.0,
        "battery_wear": 0.0,
        "unserved_cost": 0.0,
    }
    s = build_snapshot(components, (100, 100), {}, out, 0)
    solar = next(d for d in s.devices if d.kind == "solar")
    assert solar.power == pytest.approx(36.0)
    assert solar.overridden
    sources, sinks = strip_segments(s)
    assert sum(v for _, v in sources) == pytest.approx(sum(v for _, v in sinks))


def test_operating_cost_leaves_out_the_penalty(make_env):
    env = make_env()
    total = sum(env.step(max_import(env))[-1]["operating_cost"] for _ in range(5))
    assert env.renderer.shed_kwh > 0
    assert env.renderer.operating_cost == pytest.approx(total)


@pytest.mark.parametrize("theme", THEMES.values(), ids=THEMES)
def test_text_on_device_colors_is_readable(theme):
    assert all(contrast(ink_on(c), c) >= 4.5 for c in theme.kinds.values())


def test_status_names_the_worst_problem_first(make_env):
    env = make_env()
    env.step({})
    calm = env.renderer.snapshot
    cut = replace(calm, charging_cut=12.0)
    assert "cut charging by 12 kW" in status(cut, DARK)[0]
    assert "Load shed: 3.0 kW" in status(replace(cut, unserved=3.0), DARK)[0]


# --- Layout


@pytest.mark.parametrize("size", SIZES)
def test_everything_fits_without_overlap(make_env, size):
    env = make_env()
    env.step({})
    window = pygame.Rect((0, 0), size)
    layout = compute_layout(size)
    geometry = compute_geometry(layout, env.renderer.snapshot.devices)
    rects = [rect for _, rect in geometry.cards] + [geometry.bus]
    rects += layout.panels.values()
    rects += [layout.header, layout.footer]
    for i, rect in enumerate(rects):
        assert window.contains(rect)
        assert rect.collidelist(rects[i + 1 :]) == -1


@pytest.mark.parametrize("size", UPRIGHT)
def test_upright_window_is_filled_with_every_panel(make_env, size):
    env = make_env()
    env.step({})
    layout = compute_layout(size)
    assert set(layout.panels) == {"sensors", "costs", "history"}
    geometry = compute_geometry(layout, env.renderer.snapshot.devices)
    cards = [rect for _, rect in geometry.cards]
    blank = layout.diagram.h - (
        max(r.bottom for r in cards) - min(r.top for r in cards)
    )
    assert blank <= 0.05 * size[1]
    assert layout.panels["history"].bottom == layout.footer.top - layout.px(12)


@pytest.mark.parametrize("size", SIZES)
def test_controls_stay_inside_the_window(size):
    layout = compute_layout(size)
    surface = pygame.Surface(size)
    targets = draw_controls(surface, layout, DARK, Playback(), None)
    assert all(layout.footer.contains(rect) for rect, _ in targets)
    assert "speed:5" in [command for _, command in targets]


def test_narrow_window_merges_devices_and_keeps_the_total(make_env):
    env = make_env()
    env.step({})
    devices = env.renderer.snapshot.devices
    cards = compute_geometry(compute_layout((400, 600)), devices).cards
    assert len(cards) < len(devices)
    assert sum(d.count for d, _ in cards) == len(devices)
    assert sum(d.power for d, _ in cards) == pytest.approx(
        sum(d.power for d in devices)
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 50),
        (50, 50),
        (164, 200),
        (301, 400),
        (236, 250),
        (401, 500),
        (600, 600),
        (1200, 1500),
    ],
)
def test_nice_ceiling_holds_the_value(value, expected):
    limit = nice_ceiling(value)
    assert limit == expected
    assert limit % tick_count(limit) == 0


# --- Rendering


def test_charging_cut_by_the_interlock_is_drawn(make_env):
    env = make_env()
    env.step({})
    renderer = env.renderer
    before = env.render()
    renderer.snapshot = replace(renderer.snapshot, charging_cut=20.0)
    renderer.history[-1] = renderer.snapshot
    renderer._invalidate()
    assert not np.array_equal(before, env.render())


@pytest.mark.parametrize("size", [*SIZES, (200, 150), (1, 1)])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_frame_has_the_window_size(make_env, size, theme):
    env = make_env(window_size=size, theme=theme)
    assert env.render().shape == (size[1], size[0], 3)  # before the first hour
    env.step(max_import(env))
    assert env.render().shape == (size[1], size[0], 3)


def test_rgb_array_mode_does_not_wait_or_pause(make_env):
    """Saved frames have no window, so shed load must not block the run."""
    env = make_env()
    start = time.perf_counter()
    for _ in range(20):
        env.step(max_import(env))
    assert env.renderer.shed_kwh > 0
    assert time.perf_counter() - start < 5


def test_reset_clears_the_episode_but_keeps_the_speed(make_env):
    env = make_env()
    env.render()
    env.renderer.playback.speed = 4
    env.step(max_import(env))
    env.reset(seed=1)
    assert env.renderer.snapshot is None
    assert len(env.renderer.history) == 0
    assert env.renderer.shed_kwh == 0
    assert env.renderer.playback.speed == 4


# --- Window and controls


@pytest.fixture
def window(make_env):
    """Env with a (dummy) window that runs at full speed."""
    env = make_env("human")
    env.render()
    env.renderer.playback.speed = len(Playback.SPEEDS) - 1
    env.renderer.playback.stop_on_shed = False
    env.step({})
    env.renderer.render()
    pygame.event.clear()
    return env


def press(renderer, key):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
    renderer.process_events()


def test_playback_delays():
    delays = [Playback(speed=i).delay_ms for i in range(len(Playback.SPEEDS))]
    assert delays == [2000, 1000, 500, 250, 125, 0]


def test_keys_pause_step_and_switch_theme(window):
    renderer = window.renderer
    press(renderer, pygame.K_SPACE)
    assert renderer.playback.paused
    press(renderer, pygame.K_SPACE)
    assert not renderer.playback.paused
    press(renderer, pygame.K_t)
    assert renderer.theme_name == "light"

    press(renderer, pygame.K_RIGHT)
    before = window.time
    window.step({})  # returns although the view is paused
    assert window.time == before + 1
    assert renderer.playback.paused


def test_click_on_a_speed(window):
    renderer = window.renderer
    rect = next(r for r, command in renderer._targets if command == "speed:0")
    pygame.event.post(
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center)
    )
    renderer.process_events()
    assert renderer.playback.speed == 0


@pytest.mark.parametrize("stop", [True, False])
def test_shed_load_pauses_only_when_asked(window, stop):
    renderer = window.renderer
    renderer.playback.stop_on_shed = stop
    window.system.max_import_kw = 0.0
    window.system.charge_interlock = False  # so that charging overloads the grid
    renderer.playback.step_requested = True  # let the paused window return
    window.step(max_import(window))
    assert renderer.snapshot.unserved > 0
    assert renderer.playback.paused is stop


def test_closing_the_window_ends_the_run(window):
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    with pytest.raises(SystemExit):
        window.renderer.process_events()


# --- Entry points


def test_describe_run():
    bias = {"type": "bias", "mode": "optimistic", "epsilon": 0.1}
    assert describe_run("mpc", None) == "MPC, no attack"
    assert describe_run("mpc", {"type": "none"}) == "MPC, no attack"
    assert describe_run("mpc", bias) == "MPC, optimistic bias attack up to 10%"


def test_live_screenshot_saves_a_frame(config, tmp_path):
    from app.scripts.live_screenshot import save_frame

    out = tmp_path / "frame.png"
    attack = {"type": "noise", "epsilon": 0.1}
    save_frame(config, "mpc", hour=2, seed=0, out=out, attack=attack, theme="light")
    assert pygame.image.load(str(out)).get_size() == (1500, 900)


def test_live_screenshot_saves_a_looping_gif(config, tmp_path):
    from app.scripts.live_screenshot import save_frame

    out = tmp_path / "clip.gif"
    save_frame(config, "mpc", hour=2, seed=0, out=out, size=(600, 400))
    with Image.open(out) as clip:
        assert clip.info["loop"] == 0
        assert clip.n_frames > 2
