"""
Save one frame of the live renderer as an image, without opening a window.

    python -m app.scripts.live_screenshot --out paper/figures/live_view.png --hour 27

The frame shows the flows of the `--hour`-th hour of the episode. The controller
runs without attack unless `--attack` names a scripted one or the path of a saved
SAC attacker. `--size` is the image size in pixels and `--scale` the size of text
and shapes in it. For print:

    --theme light --size 2000 1840 --scale 2
"""

import argparse
import os
from pathlib import Path

from app.scripts.evaluate import SCRIPTED_ATTACKS
from app.src.factory import (
    build_attacker,
    build_ems,
    build_env,
    describe_run,
    load_config,
)


def save_frame(
    config: dict,
    controller: str,
    hour: int,
    seed: int,
    out: Path,
    attack: dict | None = None,
    theme: str = "dark",
    size: tuple[int, int] = (1500, 900),
    scale: float | None = None,
) -> None:
    """Run ``controller`` for ``hour`` hours and save the renderer frame of the last one."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    env = build_env(
        config,
        attacker=build_attacker(attack),
        render_mode="rgb_array",
        render_options={
            "caption": describe_run(controller, attack),
            "theme": theme,
            "window_size": size,
            "ui_scale": scale,
        },
    )
    ems = build_ems(config, controller)
    obs, _ = env.reset(seed=seed)
    ems.reset()
    for _ in range(hour):
        obs, *_ = env.step(ems.decide(obs))
    env.render()

    out.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(env.renderer.screen, str(out))
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="Image file to write.")
    parser.add_argument(
        "--controller", default="mpc", help="Controller name from config.yml."
    )
    parser.add_argument(
        "--hour", type=int, default=27, help="Hour of the episode to show, from 1."
    )
    parser.add_argument("--seed", type=int, default=1000, help="Episode seed.")
    parser.add_argument(
        "--attack", help=f"{', '.join(SCRIPTED_ATTACKS)} or a saved attacker."
    )
    parser.add_argument("--epsilon", type=float, default=0.1, help="Attack budget.")
    parser.add_argument("--theme", choices=("dark", "light"), default="dark")
    parser.add_argument(
        "--size", type=int, nargs=2, default=(1500, 900), metavar=("W", "H")
    )
    parser.add_argument("--scale", type=float, help="Default: from the image size.")
    args = parser.parse_args()

    attack = (
        {
            **SCRIPTED_ATTACKS.get(
                args.attack, {"type": "rl", "model_path": args.attack}
            ),
            "epsilon": args.epsilon,
        }
        if args.attack
        else None
    )
    save_frame(
        load_config(),
        args.controller,
        args.hour,
        args.seed,
        args.out,
        attack,
        args.theme,
        tuple(args.size),
        args.scale,
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
