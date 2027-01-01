"""
Train every controller and attacker behind the paper, several at a time.

    python -m app.scripts.train_all --workers 8

Finished models are marked with a `<model>.done` file and skipped, so an
interrupted run continues where it stopped. Controllers are trained in parts of
100000 steps, so an interruption loses at most one part per worker.
`--dry-run` lists the jobs. Logs go to `models/logs/`.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

MODELS = Path("models")
POLICY_SEEDS = range(5)
SHARED_STEPS = 400_000
CONTINUED_STEPS = 200_000
ATTACKER_STEPS = 200_000
POOL_ATTACKER_STEPS = 100_000
PART_STEPS = 100_000
ATTACKERS_PER_CONTROLLER = 2
# Attackers train at the largest tested budget and are evaluated at all of them.
# Against the plain MPC at a 10% budget, one trained at 20% did more damage on
# the validation weeks ($32 per day) than one trained at 10% from scratch ($17)
# or continued at 10% from the 20% one ($20).
ATTACKER_EPSILON = 0.2
# Every controller without training. `mpc_headroom_30` and `mpc_robust_20` are the
# two protections sized for a 20% budget.
PLANNERS = (
    "mpc",
    "mpc_robust",
    "mpc_headroom_20",
    "rule",
    "mpc_headroom_30",
    "mpc_robust_20",
)


@dataclass
class Job:
    name: str
    args: list[str]
    needs: list[str] = field(default_factory=list)

    @property
    def marker(self) -> Path:
        return MODELS / f"{self.name}.done"


def _attacker(name: str, victim: str, seed: int, steps: int, needs=()) -> Job:
    options = {"--victim": victim, "--epsilon": ATTACKER_EPSILON, "--seed": seed}
    args = [str(x) for pair in options.items() for x in pair]
    return Job(
        name,
        ["attacker", *args, "--timesteps", str(steps)],
        list(needs),
    )


def _controller(
    name: str, seed: int, steps: int, init: str | None = None, extra=(), needs=()
) -> list[Job]:
    """Train ``name`` in parts of ``PART_STEPS`` steps, each continuing from the one before."""
    jobs = []
    parts = steps // PART_STEPS
    for part in range(1, parts + 1):
        out = name if part == parts else f"{name}_part{part}"
        args = ["controller", "--seed", str(seed), "--timesteps", str(PART_STEPS)]
        if init:
            args += ["--init", f"models/{init}"]
        jobs.append(Job(out, [*args, *extra], [*([init] if init else []), *needs]))
        init = out
    return jobs


def build_jobs() -> list[Job]:
    """
    Controllers first, because the attackers against them have to wait. Every
    controller then gets the same number of attackers, trained equally long.
    """
    jobs = []
    for s in POLICY_SEEDS:
        pre, attacker = f"rl_pre_s{s}", f"atk_rl_pre_s{s}"
        pool = ["--epsilon", "0.1", "--attackers", f"models/{attacker}"]
        jobs += _controller(pre, s, SHARED_STEPS)
        jobs.append(_attacker(attacker, f"models/{pre}", s, POOL_ATTACKER_STEPS, [pre]))
        jobs += _controller(f"rl_s{s}", s, CONTINUED_STEPS, pre)
        jobs += _controller(f"rl_adv_s{s}", s, CONTINUED_STEPS, pre, pool, [attacker])
    victims = [(planner, planner, []) for planner in PLANNERS]
    victims += [
        (f"{family}_s{s}", f"models/{family}_s{s}", [f"{family}_s{s}"])
        for family in ("rl", "rl_adv")
        for s in POLICY_SEEDS
    ]
    for run in range(ATTACKERS_PER_CONTROLLER):
        for name, victim, needs in victims:
            jobs.append(
                _attacker(f"atk_{name}_r{run}", victim, run, ATTACKER_STEPS, needs)
            )
    return jobs


def run(jobs: list[Job], workers: int) -> list[str]:
    """Run the jobs that are not done yet and return the names of the failed ones."""
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    (MODELS / "logs").mkdir(parents=True, exist_ok=True)
    waiting = [job for job in jobs if not job.marker.exists()]
    total = len(waiting)
    running: list[tuple[Job, subprocess.Popen]] = []
    failed: list[str] = []
    while waiting or running:
        for job, process in list(running):
            if process.poll() is None:
                continue
            running.remove((job, process))
            if process.returncode == 0:
                job.marker.touch()
            else:
                failed.append(job.name)
            left = len(waiting) + len(running)
            state = "done" if process.returncode == 0 else "FAILED"
            print(f"[{total - left}/{total}] {job.name} {state}", flush=True)
        waiting = [job for job in waiting if not set(job.needs) & set(failed)]
        ready = [
            job
            for job in waiting
            if all((MODELS / f"{name}.done").exists() for name in job.needs)
        ]
        if not ready and not running:
            break
        for job in ready[: workers - len(running)]:
            waiting.remove(job)
            command = [sys.executable, "-m", "app.scripts.train", *job.args]
            command += ["--out", str(MODELS / job.name)]
            with open(MODELS / "logs" / f"{job.name}.log", "w") as log:
                process = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT, env=env
                )
            running.append((job, process))
        time.sleep(2)
    return failed


def collect_curves(jobs: list[Job], out: Path) -> None:
    """Write the validation curves of all finished models to one file."""
    done = {job.name: job for job in jobs if job.marker.exists()}
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "role", "timesteps", "validation_cost_per_day"])
        for name, job in done.items():
            with open(MODELS / f"{name}_curve.csv", encoding="utf-8") as curve:
                for row in csv.reader(list(curve)[1:]):
                    model = re.sub(r"_part\d+$", "", name)
                    writer.writerow([model, job.args[0], *row])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--only", default="", help="Regular expression; train only matching models."
    )
    parser.add_argument(
        "--curves",
        type=Path,
        help="Train nothing; collect the learning curves of the finished models here.",
    )
    args = parser.parse_args()
    jobs = [job for job in build_jobs() if re.search(args.only, job.name)]
    if args.curves:
        collect_curves(jobs, args.curves)
        return
    if args.dry_run:
        for job in jobs:
            print(job.name, "done" if job.marker.exists() else " ".join(job.args))
        steps = sum(int(job.args[job.args.index("--timesteps") + 1]) for job in jobs)
        print(f"{len(jobs)} jobs, {steps} steps")
        return
    failed = run(jobs, args.workers)
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}. See models/logs/.")


if __name__ == "__main__":
    main()
