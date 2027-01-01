"""
Save the live renderer as an image or a looping GIF, without opening a window.

    python -m app.scripts.live_screenshot --out docs/images/live_view.gif --hour 27

The image shows the flows of the `--hour`-th hour of the episode. A `.gif` file
plays the hours before it and then holds on it. The controller runs without attack unless `--attack` names a scripted one or the path of a saved
SAC attacker. `--size` is the image size in pixels and `--scale` the size of text
and shapes in it. For print:

    --theme light --size 2000 1920 --scale 2
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from app.scripts.evaluate import SCRIPTED_ATTACKS
from app.src.factory import (
    build_attacker,
    build_ems,
    build_env,
    describe_run,
    load_config,
)

GIF_FPS = 20
GIF_HOURS = 12
FRAMES_PER_HOUR = 6
# Extra frames on the last hour, so that the end is clear before the loop restarts.
HOLD_FRAMES = 28


def save_gif(frames: list[np.ndarray], out: Path) -> None:
    """Save ``frames`` as a GIF that loops forever, with one palette for all of them."""
    sample = np.concatenate([frames[0], frames[len(frames) // 2], frames[-1]])
    palette = Image.fromarray(sample).quantize(256)
    first, *rest = [
        Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE)
        for f in frames
    ]
    first.save(out, save_all=True, append_images=rest, duration=1000 // GIF_FPS, loop=0)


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
    """Run ``controller`` for ``hour`` hours and save the last one, or a clip up to it."""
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
    clip_start = hour - GIF_HOURS if out.suffix == ".gif" else hour
    frames = []
    for done in range(hour):
        obs, *_ = env.step(ems.decide(obs))
        if done >= clip_start:
            count = FRAMES_PER_HOUR + (HOLD_FRAMES if done == hour - 1 else 0)
            frames += [env.renderer.render(1 / GIF_FPS) for _ in range(count)]

    out.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        save_gif(frames, out)
    else:
        env.render()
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
