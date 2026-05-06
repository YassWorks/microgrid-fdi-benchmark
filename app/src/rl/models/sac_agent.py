from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.env_checker import check_env

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components
from app.src.utils.model_saver import save_model

from app.src.rl.wrappers.action_wrapper import MicrogridActionWrapper
from app.src.rl.wrappers.obs_wrapper import MicrogridObsWrapper


def make_env():
    conf = load_config()
    comps = build_components(conf)

    system = MicrogridSystem(components=comps, penalties={})
    env = MicrogridEnv(system=system)

    env = MicrogridActionWrapper(env)
    print("Action space:", env.action_space)
    env = MicrogridObsWrapper(env)
    print("Observation space:", env.observation_space)

    return env


env = DummyVecEnv([make_env])

check_env(env.envs[0])

model = SAC(
    "MlpPolicy",
    env,
    device="cuda",
    verbose=1,
    learning_rate=3e-4,
    buffer_size=500_000,
    batch_size=256,
    gamma=0.99,
    tau=0.005,
    ent_coef="auto",
)

model.learn(total_timesteps=2)


save_model(model)
