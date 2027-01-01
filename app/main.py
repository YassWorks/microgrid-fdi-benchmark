"""Run the controller and attacker named under `live` in config.yml in the Pygame renderer."""

from app.src.factory import (
    build_attacker,
    build_ems,
    build_env,
    describe_run,
    load_config,
)


def main() -> None:
    config = load_config()
    live = config["live"]

    env = build_env(
        config,
        attacker=build_attacker(live.get("attacker")),
        render_mode="human",
        render_options={
            "caption": describe_run(live["controller"], live.get("attacker"))
        },
    )
    ems = build_ems(config, live["controller"])

    try:
        while True:
            obs, _ = env.reset()
            ems.reset()
            truncated = False
            while not truncated:
                obs, _, _, truncated, _ = env.step(ems.decide(obs))
    except SystemExit:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
