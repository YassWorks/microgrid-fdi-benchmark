import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.rl.benchmark import run_benchmark
from app.src.rl.inference import SacPolicyAdapter
from app.src.utils.component_factory import build_components


def build_env() -> MicrogridEnv:
    conf = load_config()
    comps = build_components(conf)
    system = MicrogridSystem(components=comps, penalties=conf.get("penalties", {}))
    return MicrogridEnv(system=system)


def run_prediction_rollout(
    *,
    model_path: str | None = None,
    steps: int = 26,
    seed: int | None = 7,
) -> None:
    env = build_env()
    policy = SacPolicyAdapter.load(model_path)
    obs, _ = env.reset(seed=seed)
    policy.bind_env(env)

    try:
        for step in range(steps):
            prediction = policy.predict(obs)
            obs, reward, terminated, truncated, info = env.step(prediction.action_dict)

            print(f"Step {step}")
            print(f"Reward: {reward:+.3f}")
            print(f"Balance: {env.balance:,.2f}")
            if prediction.summary.generation_targets:
                print("Generation targets:", prediction.summary.generation_targets)
            if prediction.summary.storage_targets:
                print("Storage targets:", prediction.summary.storage_targets)
            print(
                "Grid import/export:",
                f"{info.get('needed_import_kwh', 0.0):.3f}",
                "/",
                f"{info.get('excess_export_kwh', 0.0):.3f}",
            )
            print()

            if terminated or truncated:
                print("Episode finished")
                obs, _ = env.reset(seed=seed)
                policy.bind_env(env)
    finally:
        env.close()


def run_benchmark_cli(
    *,
    model_path: str | None = None,
    episodes: int = 3,
    horizon: int = 48,
) -> None:
    policy = SacPolicyAdapter.load(model_path)
    comparison = run_benchmark(policy, episodes=episodes, horizon=horizon)

    print(f"Benchmark: {comparison.episodes} episodes, {comparison.horizon} steps")
    print(comparison.note)
    print()
    for result in comparison.results:
        print(result.label)
        print(f"  Mean return:      {result.mean_return:+.3f}")
        print(f"  Final balance:    {result.mean_final_balance:,.2f}")
        print(f"  Import:           {result.mean_import_kwh:.3f} kWh")
        print(f"  Export:           {result.mean_export_kwh:.3f} kWh")
        print(f"  Unmet load:       {result.mean_unmet_load_kwh:.3f} kWh")
        print(f"  Curtailed:        {result.mean_curtailed_kwh:.3f} kWh")
        print(
            f"  Endings:          terminated {result.terminations}/{result.episodes}, "
            f"truncated {result.truncations}/{result.episodes}"
        )
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Model rollout and benchmarking helper for the microgrid environment."
    )
    subparsers = parser.add_subparsers(dest="command")

    predict_parser = subparsers.add_parser("predict", help="Run a live rollout with model actions.")
    predict_parser.add_argument("--model-path", default=None)
    predict_parser.add_argument("--steps", type=int, default=26)
    predict_parser.add_argument("--seed", type=int, default=7)

    benchmark_parser = subparsers.add_parser("benchmark", help="Compare model policy against EMS.")
    benchmark_parser.add_argument("--model-path", default=None)
    benchmark_parser.add_argument("--episodes", type=int, default=3)
    benchmark_parser.add_argument("--horizon", type=int, default=48)

    args = parser.parse_args()
    if args.command in {None, "predict"}:
        run_prediction_rollout(
            model_path=getattr(args, "model_path", None),
            steps=getattr(args, "steps", 26),
            seed=getattr(args, "seed", 7),
        )
        return

    run_benchmark_cli(
        model_path=args.model_path,
        episodes=args.episodes,
        horizon=args.horizon,
    )


if __name__ == "__main__":
    main()
