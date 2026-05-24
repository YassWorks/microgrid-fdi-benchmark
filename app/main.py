import time

from app.src.config.component_registry import load_config
from app.src.utils.component_factory import build_ems, build_env
from app.src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    conf = load_config()

    env = build_env(conf)
    ems = build_ems(conf)

    if hasattr(ems, "bind_env"):  # for RL EMS
        ems.bind_env(env)

    obs, _ = env.reset()

    while True:
        action = ems.decide(obs)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    env.close()
    time.sleep(1)


if __name__ == "__main__":
    main()
