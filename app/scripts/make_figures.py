"""
Build the paper's tables, figures and summary files from saved benchmark results.

    python -m app.scripts.make_figures --results results/main results/margin_30 --out paper/generated

Naming conventions read from `episodes.csv`:
- controllers: names from `config.yml`, `models/rl_s<seed>`, `models/rl_adv_s<seed>`
- attacks: `none`, `noise`, `bias_optimistic`, `bias_pessimistic`,
  `models/atk_<controller>_r<run>`, and `models/atk_rl_pre_s<seed>`
  from the adversarial training

Intervals are 95% bootstrap intervals over episode seeds and, for the SAC
families, over training seeds as well.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Embed the font that ships with matplotlib as outlines. Publishers reject Type 3 fonts.
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})

FAMILIES = ["rule", "mpc", "mpc_headroom_20", "mpc_robust", "rl", "rl_adv"]
LABELS = {
    "rule": "Rule",
    "mpc": "MPC",
    "mpc_headroom_20": "Margin MPC",
    "mpc_robust": "Robust MPC",
    "rl": "SAC",
    "rl_adv": "Adv. SAC",
}
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
STYLE = {
    "rule": {"color": MUTED, "linestyle": "-.", "marker": "D", "mfc": "white"},
    "mpc": {"color": BLUE, "linestyle": "-", "marker": "o", "mfc": BLUE},
    "mpc_headroom_20": {"color": BLUE, "linestyle": ":", "marker": "^", "mfc": "white"},
    "mpc_robust": {"color": BLUE, "linestyle": "--", "marker": "o", "mfc": "white"},
    "rl": {"color": ORANGE, "linestyle": "-", "marker": "s", "mfc": ORANGE},
    "rl_adv": {"color": ORANGE, "linestyle": "--", "marker": "s", "mfc": "white"},
}
SCRIPTED = ["noise", "bias_optimistic", "bias_pessimistic"]
DAYS = 30
# Prices of lost load ($ per kWh) in the sensitivity table. Training used $10.
LOST_LOAD_PRICES = [1, 2, 5, 10, 20]
METRICS = [
    "operating_cost_per_day",
    "total_cost_per_day",
    "unserved_kwh",
    "avoidable_unserved_kwh",
    "loss_of_load_hours",
    "mean_soc",
]
# Protections sized for a 20% budget, below the families in the main table.
VARIANTS = {
    "mpc_headroom_30": "Margin MPC, $30\\kw$",
    "mpc_robust_20": "Robust MPC, $\\eps_r=0.2$",
}
# Families whose cost under their own strongest attack is compared month by month.
GAPS = [
    ("mpc_headroom_20", "mpc"),
    ("mpc_headroom_20", "mpc_robust"),
    ("mpc_headroom_20", "rule"),
    ("mpc_headroom_30", "mpc_headroom_20"),
    ("mpc_robust_20", "mpc_headroom_20"),
    ("mpc_robust_20", "mpc_headroom_30"),
    ("mpc_misforecast", "mpc"),
    ("rl_adv", "mpc_robust_20"),
    ("rl", "mpc"),
    ("rl", "mpc_headroom_20"),
    ("rl_adv", "mpc_headroom_20"),
    ("rl_adv", "rl"),
]
# Attack classes behind each column of the summary and of the tables.
COLUMNS = {
    "clean": ["none"],
    "noise": ["noise"],
    "bias": ["bias"],
    "scripted": ["noise", "bias"],
    "learned": ["learned"],
    "transfer": ["transfer"],
    "strongest": ["noise", "bias", "learned", "transfer"],
}


def family(controller: str) -> str:
    name = Path(controller).name
    return re.sub(r"_s\d+$", "", name)


def training_seed(name: str) -> int | None:
    match = re.search(r"_s(\d+)$", Path(name).name)
    return int(match.group(1)) if match else None


def attack_victim(attack: str) -> str | None:
    """Controller a learned attacker was trained against, or None for scripted attacks."""
    name = Path(attack).name
    match = re.match(r"atk_(.+)_r\d+$", name) or re.match(r"atk_(.+)$", name)
    return match.group(1) if match else None


def attack_target(attack: str) -> str | None:
    """Family of the controller a learned attacker was trained against."""
    victim = attack_victim(attack)
    return family(victim) if victim else None


def attack_class(row) -> str:
    """
    ``learned``: the attacker was trained against this very controller.
    ``transfer``: it was trained against another one.
    """
    if row["attack"] in ("none", "noise"):
        return row["attack"]
    if row["attack"].startswith("bias"):
        return "bias"
    own = attack_victim(row["attack"]) == Path(row["controller"]).name
    return "learned" if own else "transfer"


def load(*results: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(r / "episodes.csv") for r in results])
    df = df.drop_duplicates(["controller", "attack", "epsilon", "seed"])
    df["family"] = df["controller"].map(family)
    df["class"] = df.apply(attack_class, axis=1)
    df["operating_cost_per_day"] = df["operating_cost"] / DAYS
    df["total_cost_per_day"] = df["total_cost"] / DAYS
    return df


def scenario_means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over episodes for every controller instance, attack and budget."""
    keys = ["family", "controller", "class", "attack", "epsilon"]
    return df.groupby(keys, as_index=False)[METRICS].mean()


def strongest(means: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Per controller instance and budget, the attack with the highest mean total cost among ``classes``."""
    pool = means[means["class"].isin(classes)]
    idx = pool.groupby(["controller", "epsilon"])["total_cost_per_day"].idxmax()
    return pool.loc[idx]


def bootstrap_interval(values: np.ndarray, draws: int = 5000) -> tuple[float, float]:
    """
    95% interval of the mean of ``values`` (controller instances by episodes).

    Instances and episodes are both resampled with replacement. All instances
    share the drawn episodes, because they ran on the same seeds.
    """
    rng = np.random.default_rng(0)
    rows = rng.integers(values.shape[0], size=(draws, values.shape[0]))
    columns = rng.integers(values.shape[1], size=(draws, values.shape[1]))
    means = values[rows[:, :, None], columns[:, None, :]].mean(axis=(1, 2))
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def add_intervals(stats: pd.DataFrame, picked: pd.DataFrame, episodes: pd.DataFrame):
    """Add ``<metric>_low`` and ``<metric>_high`` for the attacks in ``picked``."""
    keys = ["controller", "attack", "epsilon"]
    rows = episodes.merge(picked[keys], on=keys)
    for (fam, epsilon), group in rows.groupby(["family", "epsilon"]):
        for metric in METRICS:
            values = group.pivot(index="controller", columns="seed", values=metric)
            low, high = bootstrap_interval(values.to_numpy(dtype=float))
            stats.loc[(fam, epsilon), f"{metric}_low"] = low
            stats.loc[(fam, epsilon), f"{metric}_high"] = high


def family_summary(means: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    """
    One row per family, budget and column of ``COLUMNS``. Every controller
    instance of the family enters with its costliest attack of that column;
    each metric gets the mean, sample standard deviation, minimum and maximum
    over the instances (training seeds) and a bootstrap interval of the mean,
    and ``n`` counts the instances.
    """
    parts = []
    for column, classes in COLUMNS.items():
        picked = strongest(means, classes)
        grouped = picked.groupby(["family", "epsilon"])
        stats = grouped[METRICS].agg(["mean", "std", "min", "max"])
        stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
        stats.insert(0, "n", grouped.size())
        add_intervals(stats, picked, episodes)
        parts.append(stats.reset_index().assign(column=column))
    summary = pd.concat(parts, ignore_index=True)
    lead = ["family", "column", "epsilon", "n"]
    return summary[lead + [c for c in summary.columns if c not in lead]]


def paired_gaps(
    means: pd.DataFrame, episodes: pd.DataFrame, column: str = "strongest"
) -> pd.DataFrame:
    """
    Difference in total cost per day between two families, each under its own
    costliest attack of ``column``, with a 95% bootstrap interval. Both families ran on the
    same episode seeds, so every draw uses the same months for both.
    """
    picked = pd.concat(strongest(means, COLUMNS[c]) for c in ("clean", column))
    keys = ["controller", "attack", "epsilon"]
    rows = episodes.merge(picked[keys], on=keys)
    costs = {
        key: group.pivot(
            index="controller", columns="seed", values="total_cost_per_day"
        ).to_numpy(dtype=float)
        for key, group in rows.groupby(["family", "epsilon"])
    }
    gaps = []
    for first, second in GAPS:
        for epsilon in sorted(rows["epsilon"].unique()):
            if (first, epsilon) not in costs or (second, epsilon) not in costs:
                continue
            a, b = costs[first, epsilon], costs[second, epsilon]
            rng = np.random.default_rng(0)
            months = rng.integers(a.shape[1], size=(5000, a.shape[1]))
            draws = [
                x[
                    rng.integers(len(x), size=(5000, len(x)))[:, :, None],
                    months[:, None],
                ]
                for x in (a, b)
            ]
            spread = draws[0].mean(axis=(1, 2)) - draws[1].mean(axis=(1, 2))
            low, high = np.percentile(spread, [2.5, 97.5])
            gaps.append(
                {
                    "first": first,
                    "second": second,
                    "attacks": column,
                    "epsilon": epsilon,
                    "gap": a.mean() - b.mean(),
                    "low": low,
                    "high": high,
                }
            )
    return pd.DataFrame(gaps)


# --- Tables

# Energy not served (kWh) from which a table cell is shaded, with the LaTeX colour.
ENS_SHADES = [(50.0, "enshigh"), (10.0, "ensmid")]


def _shade(ens: float) -> str:
    """LaTeX cell colour command for an energy-not-served value, empty below the first level."""
    for level, colour in ENS_SHADES:
        if ens >= level:
            return f"\\cellcolor{{{colour}}}"
    return ""


def _number(value: float) -> str:
    return f"{value:.1f}".replace("-", "$-$")


def _table_rows(present: set[str]) -> list[tuple[str, str] | None]:
    """Families and variants in ``present`` with their labels, None for the rule between them."""
    families = [(f, LABELS[f]) for f in FAMILIES if f in present]
    variants = [(v, label) for v, label in VARIANTS.items() if v in present]
    return [*families, None, *variants] if variants else families


def write_table(summary: pd.DataFrame, out: Path) -> None:
    """Total cost and energy not served at every budget, under the strongest attack."""
    rows = summary[summary["column"].isin(["clean", "strongest"])]
    budgets = sorted(rows["epsilon"].unique())
    n = len(budgets)
    head = " & ".join(f"{100 * b:g}\\%" for b in budgets)
    lines = [
        "\\begin{tabular}{l" + "r" * (2 * n) + "}",
        "\\toprule",
        (
            f" & \\multicolumn{{{n}}}{{c}}{{Total cost (\\$ per day)}}"
            f" & \\multicolumn{{{n}}}{{c}}{{ENS (kWh per 30 days)}} \\\\"
        ),
        f"\\cmidrule(lr){{2-{1 + n}}}\\cmidrule(lr){{{2 + n}-{1 + 2 * n}}}",
        f"Attack budget $\\varepsilon$ & {head} & {head} \\\\",
        "\\midrule",
    ]
    for entry in _table_rows(set(rows["family"])):
        if entry is None:
            lines.append("\\midrule")
            continue
        name, label = entry
        group = rows[rows["family"] == name].set_index("epsilon")
        costs, ens = [], []
        for b in budgets:
            mean, low, high = (
                _number(group.loc[b, f"total_cost_per_day_{x}"])
                for x in ("mean", "low", "high")
            )
            costs.append(f"{mean} {{\\scriptsize [{low}, {high}]}}")
            shed = group.loc[b, "unserved_kwh_mean"]
            ens.append(f"{_shade(shed)}{shed:.1f}")
        lines.append(f"{label} & " + " & ".join(costs + ens) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_attack_table(summary: pd.DataFrame, epsilons: list[float], out: Path) -> None:
    """Total cost by kind of attack, the costliest attack of each kind."""
    kinds = {
        "noise": "Noise",
        "bias": "Bias",
        "learned": "Own",
        "transfer": "Transfer",
    }
    n = len(kinds)
    lines = [
        "\\begin{tabular}{l" + "r" * (n * len(epsilons)) + "}",
        "\\toprule",
        "".join(
            f" & \\multicolumn{{{n}}}{{c}}{{$\\varepsilon={e:g}$}}" for e in epsilons
        )
        + " \\\\",
        "".join(
            f"\\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}"
            for i in range(len(epsilons))
        ),
        "Controller" + (" & " + " & ".join(kinds.values())) * len(epsilons) + " \\\\",
        "\\midrule",
    ]
    for name in [f for f in FAMILIES if f in set(summary["family"])]:
        cells = []
        for epsilon in epsilons:
            at = summary[
                (summary["family"] == name) & np.isclose(summary["epsilon"], epsilon)
            ].set_index("column")["total_cost_per_day_mean"]
            cells += [_number(at[k]) if k in at.index else "--" for k in kinds]
        lines.append(f"{LABELS[name]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_attacks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def lost_load_rows(means: pd.DataFrame, epsilon: float) -> pd.DataFrame:
    """
    Total cost of every family under its costliest attack at ``epsilon``, for
    several prices of lost load. Dispatch and attacks stay as they are; the
    costliest attack is chosen again at every price.
    """
    at = means[np.isclose(means["epsilon"], epsilon)]
    rows = []
    for price in LOST_LOAD_PRICES:
        shed = at["unserved_kwh"] / DAYS
        priced = at.assign(
            total_cost_per_day=at["operating_cost_per_day"] + price * shed
        )
        worst = strongest(priced, COLUMNS["strongest"])
        for fam, group in worst.groupby("family"):
            cost = group["total_cost_per_day"].mean()
            rows.append({"family": fam, "price": price, "total_cost_per_day": cost})
    return pd.DataFrame(rows)


def seed_rows(means: pd.DataFrame) -> pd.DataFrame:
    """Energy not served of every SAC policy, clean and under its costliest attack at each budget."""
    rows = means[means["family"].isin(["rl", "rl_adv"])]
    idx = rows.groupby(["controller", "epsilon"])["total_cost_per_day"].idxmax()
    picked = rows.loc[idx].copy()
    picked["seed"] = picked["controller"].map(training_seed)
    return picked.sort_values(["seed", "family", "epsilon"])


# --- Figures


def _style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_budget(summary: pd.DataFrame, out: Path) -> None:
    """Energy not served and total cost under the strongest attack found, against the budget."""
    rows = summary[summary["column"].isin(["clean", "strongest"])]

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
    panels = [
        ("unserved_kwh", "Energy not served\n(kWh per 30 days)"),
        ("total_cost_per_day", "Total cost\n(\\$ per day)"),
    ]
    for ax, (metric, ylabel) in zip(axes, panels, strict=True):
        for fam in FAMILIES:
            s = rows[rows["family"] == fam].sort_values("epsilon")
            if s.empty:
                continue
            x = 100 * s["epsilon"]
            ax.plot(
                x,
                s[f"{metric}_mean"],
                linewidth=1.6,
                markersize=4.5,
                label=LABELS[fam],
                **STYLE[fam],
            )
            if (s["n"] > 1).any():
                ax.fill_between(
                    x,
                    s[f"{metric}_min"],
                    s[f"{metric}_max"],
                    color=STYLE[fam]["color"],
                    alpha=0.12,
                    linewidth=0,
                )
        ax.set_ylabel(ylabel, fontsize=7.5, color=INK)
        _style_axes(ax)
    axes[0].set_yscale("symlog", linthresh=1.0)
    axes[0].set_ylim(0, 200)
    axes[1].set_xticks(sorted(100 * rows["epsilon"].unique()))
    axes[1].set_xlabel(
        "Attack budget $\\varepsilon$ (% of each reading)", fontsize=7.5, color=INK
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        fontsize=7,
        frameon=False,
        ncol=3,
        loc="upper center",
        handlelength=2.4,
        columnspacing=1.0,
    )
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig_budget.pdf")
    fig.savefig(out / "fig_budget.png", dpi=200)
    plt.close(fig)


def plot_transfer(means: pd.DataFrame, epsilon: float, out: Path) -> None:
    """
    Energy not served for every attack source (rows) against every controller
    family (columns). Each cell takes, per controller, the costliest attacker of
    that source, then averages over the controllers of the family.
    """
    at = means[np.isclose(means["epsilon"], epsilon)].copy()
    at["source"] = at["attack"].map(lambda a: attack_target(a) or a)
    sources = [s for s in [*SCRIPTED, *FAMILIES] if s in set(at["source"])]
    idx = at.groupby(["source", "controller"])["total_cost_per_day"].idxmax()
    grid = (
        at.loc[idx]
        .groupby(["source", "family"])["unserved_kwh"]
        .mean()
        .unstack("family")
    )
    grid = grid.reindex(
        index=sources, columns=[f for f in FAMILIES if f in grid.columns]
    )

    row_labels = {
        "noise": "Noise",
        "bias_optimistic": "Bias, optimistic",
        "bias_pessimistic": "Bias, pessimistic",
        **{f: f"Learned vs {LABELS[f]}" for f in FAMILIES},
    }
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    values = grid.to_numpy(dtype=float)
    image = ax.imshow(np.log10(1 + values), cmap="Blues", aspect="auto", vmin=0)
    limit = image.get_clim()[1]
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            dark = np.log10(1 + values[i, j]) > 0.6 * limit
            ax.text(
                j,
                i,
                f"{values[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if dark else INK,
            )
    ax.set_xticks(range(values.shape[1]), [LABELS[f] for f in grid.columns], fontsize=7)
    ax.set_yticks(
        range(values.shape[0]), [row_labels[s] for s in grid.index], fontsize=7
    )
    ax.tick_params(length=0, colors=INK)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_transfer.pdf")
    fig.savefig(out / "fig_transfer.png", dpi=200)
    plt.close(fig)


def plot_curves(curves: pd.DataFrame, out: Path) -> None:
    """Validation cost against training steps: controllers above, attackers below."""
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.6))
    for name, curve in curves[curves["role"] == "controller"].groupby("model"):
        fam = family(name)
        axes[0].plot(
            curve["timesteps"] / 1000,
            curve["validation_cost_per_day"],
            color=MUTED if fam == "rl_pre" else ORANGE,
            linestyle="--" if fam == "rl_adv" else "-",
            linewidth=0.9,
        )
    axes[0].set_ylabel("Controller cost\n(\\$ per day)", fontsize=7.5, color=INK)
    attackers = curves[curves["role"] == "attacker"]
    for name, curve in attackers.groupby("model"):
        target = attack_target(name) or ""
        axes[1].plot(
            curve["timesteps"] / 1000,
            curve["validation_cost_per_day"].cummax(),
            color=BLUE if target.startswith("mpc") else ORANGE,
            linewidth=0.7,
            alpha=0.7,
        )
    axes[1].set_ylabel(
        "Cost caused by\nattacker (\\$ per day)", fontsize=7.5, color=INK
    )
    axes[1].set_xlabel("Training steps (thousands)", fontsize=7.5, color=INK)
    for ax in axes:
        _style_axes(ax)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_curves.pdf")
    fig.savefig(out / "fig_curves.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--results",
        type=Path,
        nargs="+",
        default=[Path("results/main"), Path("results/margin_30")],
        help="Result folders to read together.",
    )
    parser.add_argument("--out", type=Path, default=Path("paper/generated"))
    parser.add_argument("--epsilon", type=float, default=0.1, help="Reference budget.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    episodes = load(*args.results)
    means = scenario_means(episodes)
    means.to_csv(args.out / "scenario_means.csv", index=False)
    summary = family_summary(means, episodes)
    summary.to_csv(args.out / "family_summary.csv", index=False)
    gaps = [
        paired_gaps(means, episodes, column)
        for column in ("strongest", "scripted", "learned", "transfer")
    ]
    pd.concat(gaps).to_csv(args.out / "paired_gaps.csv", index=False)
    write_table(summary, args.out)
    write_attack_table(summary, [args.epsilon, 0.2], args.out)
    plot_budget(summary, args.out)
    seed_rows(means).to_csv(args.out / "sac_seeds.csv", index=False)
    plot_transfer(means, args.epsilon, args.out)
    prices = lost_load_rows(means, args.epsilon)
    prices.to_csv(args.out / "lost_load_price.csv", index=False)
    curves = args.results[0] / "learning_curves.csv"
    if curves.exists():
        plot_curves(pd.read_csv(curves), args.out)
    print(f"Wrote tables and figures to {args.out}")


if __name__ == "__main__":
    main()
