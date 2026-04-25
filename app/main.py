from pprint import pprint
from src.env.microgrid import MicrogridEnv
from src.env.microgrid import MicrogridSystem
from src.config.component_registery import load_config
from src.utils.component_factory import build_components

def test_microgrid_env():
    conf = load_config()

    comps = build_components(conf)
    print("Built components:", comps)


    system = MicrogridSystem(components=comps, penalties={})
    env = MicrogridEnv(system=system)
    action_space = env.action_space.sample()
    print("action space type is : ", type(env.action_space))
    print("Sampled action space: \n")
    pprint(action_space)

    obs = env.reset()
    for _ in range(2): 
        action_space = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action_space)

        print("\nObservation:")
        pprint(obs)
        print("\nreward:", reward)

if __name__ == "__main__":
    test_microgrid_env()