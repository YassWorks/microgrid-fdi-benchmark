import time

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components
from app.src.utils.monitoring import Monitoring
from app.src.utils.logger import get_logger


logger = get_logger(__name__)


def main() -> None:
    Monitoring.start_metrics_server(port=8000)

    while True:
        conf = load_config()

        comps = build_components(conf)

        system = MicrogridSystem(components=comps, penalties={})
        env = MicrogridEnv(system=system)

        action: dict = {"routing": {}, "setpoints": {}}

        obs = env.reset()

        for i in range(10):
            obs, reward, terminated, truncated, info = env.step(action)
            logger.info("Step number: %d", i)
        time.sleep(1)


if __name__ == "__main__":
    main()
