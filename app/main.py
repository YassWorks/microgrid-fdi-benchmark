import json
import time
import warnings

warnings.filterwarnings(
    "ignore",
    message=".*pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

from app.src.config.component_registry import load_config
from app.src.utils.component_factory import build_ems, build_env


def main() -> None:
    conf = load_config()

    env = build_env(conf, render_mode="human")
    ems = build_ems(conf)

    if hasattr(ems, "bind_env"):  # for RL EMS
        ems.bind_env(env)

    episode_length = 100

    for episode in range(episode_length):
        obs, _ = env.reset()

        i = 0
        while True:
            action = ems.decide(obs)
            obs, _, terminated, truncated, info = env.step(action)
            # print("Episode {} Iteration {}".format(episode + 1, i))
            # print(json.dumps(info, indent=2))
            # print("--------------------------------------------\n")
            i += 1
            if terminated or truncated:
                print("Episode {} ended after {} timesteps".format(episode + 1, i))
                break

    print("Simulation complete. Window stays open for inspection.")
    print("Close the window to exit.")
    while True:
        try:
            env.render()
        except SystemExit:
            break

    env.close()
    time.sleep(0.2)


if __name__ == "__main__":
    main()
