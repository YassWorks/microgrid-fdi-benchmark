"""
Save one frame of the live renderer as an image, without opening a window.

    python -m app.scripts.live_screenshot --out paper/figures/live_view.png --hour 27

The controller runs without attack from the start of the episode, and the
frame shows the hour given by `--hour`.
"""

import argparse
import os
from pathlib import Path

from app.src.factory import build_ems, build_env, load_config

# Camera that fits the whole diagram between the legend and the decision panel.
ZOOM, PAN = 0.47, (560, -75)


def save_frame(config: dict, controller: str, hour: int, seed: int, out: Path) -> None:
    """Run ``controller`` for ``hour`` hours and save the renderer frame of the last one."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from app.src.env.rendering.renderer import MicrogridRenderer

    env = build_env(config, attacker=None)
    ems = build_ems(config, controller)
    obs, _ = env.reset(seed=seed)
    ems.reset()
    renderer = MicrogridRenderer(env.system.components, "rgb_array")
    renderer.layout.apply_zoom(ZOOM, renderer.screen.get_rect().center)
    renderer.layout.pan(*PAN)

    for _ in range(hour):
        action = ems.decide(obs)
        obs, _, _, _, step = env.step(action)
        renderer.update(action, step, env.time, -env.cumulative_cost)
        renderer.render()

    out.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(renderer.screen, str(out))
    renderer.close()
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="Image file to write.")
    parser.add_argument(
        "--controller", default="mpc", help="Controller name or model path."
    )
    parser.add_argument(
        "--hour", type=int, default=27, help="Hour of the episode to show."
    )
    parser.add_argument("--seed", type=int, default=1000, help="Episode seed.")
    args = parser.parse_args()

    save_frame(load_config(), args.controller, args.hour, args.seed, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
