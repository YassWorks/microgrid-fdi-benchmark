"""Write <report>.provenance.json next to an evaluation report.

Run from the repo root, right after the evaluation:
    uv run python .claude/skills/eval-run/scripts/provenance.py <report.json> --command "<exact command>"
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("app/src/config/components.yml")
FINGERPRINT_FILES = [
    "app/src/env/composite/microgrid_system.py",
    "app/src/env/microgrid.py",
    "app/src/env/evaluation/reward.py",
    "app/src/env/components/external/pricing.py",
    "app/src/env/components/external/weather.py",
    "app/src/env/components/load/load.py",
    "app/src/env/components/storage/battery.py",
    "app/src/env/components/generation/solar.py",
    "app/src/env/components/generation/wind.py",
    "app/src/env/components/ems/deterministic_ems.py",
    "app/src/solver/myopic_lp.py",
    "app/src/rl/inference.py",
    "app/src/rl/wrappers/action_smoothing_wrapper.py",
    "app/src/rl/wrappers/action_wrapper.py",
    "app/src/rl/wrappers/obs_wrapper.py",
    "app/src/attacks/rl_attacker.py",
    "app/src/utils/component_factory.py",
    "app/src/evaluation/robustness.py",
]
PACKAGES = ["stable-baselines3", "gymnasium", "gurobipy", "numpy"]


def sha256_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def model_paths(config: dict) -> list[str]:
    sections = [config.get("ems", {}).get("config", {}), config.get("attacker", {})]
    keys = ("model_path", "vec_normalize_path")
    return [section[key] for section in sections for key in keys if section.get(key)]


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--command", default=None, help="Exact command that produced the report.")
    args = parser.parse_args()

    sys.path.insert(0, str(Path.cwd()))
    import torch

    from app.src.utils.settings import get_settings

    report = json.loads(args.report.read_text(encoding="utf-8"))
    config_path = Path(report.get("config_path") or DEFAULT_CONFIG)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dirty_files = git("status", "--porcelain").splitlines()
    settings = get_settings()

    record = {
        "report": args.report.as_posix(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": args.command,
        "seeds": report.get("seeds"),
        "git": {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_files": dirty_files,
            "dirty_diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest() if dirty_files else None,
        },
        "config": {"path": config_path.as_posix(), "sha256": sha256_file(config_path), "content": config},
        "models": {path: sha256_file(Path(path)) for path in model_paths(config)},
        "code_fingerprint": {path: sha256_file(Path(path)) for path in FINGERPRINT_FILES},
        "settings": {
            "default_smoothing_alpha": settings.default_smoothing_alpha,
            "default_total_timesteps": settings.default_total_timesteps,
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": {"version": torch.__version__, "cuda_available": torch.cuda.is_available()},
        "packages": {name: package_version(name) for name in PACKAGES},
    }

    out_path = args.report.with_suffix(".provenance.json")
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(out_path.as_posix())


if __name__ == "__main__":
    main()
