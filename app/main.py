import json
import time

from app.src.config.component_registry import load_config
from app.src.utils.component_factory import build_ems, build_env


def main() -> None:
    conf = load_config()

    env = build_env(conf)
    ems = build_ems(conf)

    if hasattr(ems, "bind_env"):  # for RL EMS
        ems.bind_env(env)

    obs, _ = env.reset()

    i = 0
    while True:
        action = ems.decide(obs)
        obs, _, terminated, truncated, info = env.step(action)
        print("Iteration ", i)
        print(json.dumps(info, indent=2))
        print("-------------------------------------------\n")
        i += 1
        if terminated or truncated:
            print("Episode broken after {} timesteps".format(i))
            break

    env.close()
    time.sleep(1)


if __name__ == "__main__":
    main()
