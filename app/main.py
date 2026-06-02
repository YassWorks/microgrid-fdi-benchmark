import time
import warnings

warnings.filterwarnings(
    "ignore",
    message=".*pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

from app.src.config.component_registry import load_config
from app.src.utils.component_factory import build_ems, build_env
from app.src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    conf = load_config()

    env = build_env(conf, render_mode="human")
    ems = build_ems(conf)

    if hasattr(ems, "bind_env"):  # for RL EMS
        ems.bind_env(env)

    episodes_count = 100

    for episode in range(episodes_count):
        obs, _ = env.reset()
        if hasattr(ems, "reset"):
            ems.reset()

        i = 0
        while True:
            action = ems.decide(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            i += 1
            if terminated or truncated:
                logger.info(
                    "Episode {} ended after {} timesteps".format(episode + 1, i)
                )
                break

    logger.info("Simulation complete. Window stays open for inspection.")
    logger.info("Close the window to exit.")
    while True:
        try:
            env.render()
        except SystemExit:
            break

    env.close()
    time.sleep(0.2)


if __name__ == "__main__":
    main()
