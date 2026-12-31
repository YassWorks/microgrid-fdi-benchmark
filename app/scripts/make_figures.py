"""
Build the paper's tables, figures and number macros from saved benchmark results.

    python -m app.scripts.make_figures --results results/main --out paper/generated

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
# Design budget of every planner in the robust MPC sensitivity table.
ROBUST_DESIGNS = {
    "mpc": 0.0,
    "mpc_robust_05": 0.05,
    "mpc_robust": 0.1,
    "mpc_robust_20": 0.2,
}
# Attack classes behind each column of the summary and of the main table.
COLUMNS = {
    "clean": ["none"],
    "noise": ["noise"],
    "bias": ["bias"],
    "learned": ["learned"],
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


def load(results: Path) -> pd.DataFrame:
    df = pd.read_csv(results / "episodes.csv")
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


# --- Table

# Energy not served (kWh) from which a table cell is shaded, with the LaTeX colour.
ENS_SHADES = [(100.0, "enshigh"), (10.0, "ensmid")]


def _shade(ens: float) -> str:
    """LaTeX cell colour command for an energy-not-served value, empty below the first level."""
    for level, colour in ENS_SHADES:
        if ens >= level:
            return f"\\cellcolor{{{colour}}}"
    return ""


def _cell(row: pd.DataFrame, metric: str, digits: int) -> str:
    if row.empty:
        return "--"
    mean, low, high = (row[f"{metric}_{x}"].iloc[0] for x in ("mean", "low", "high"))
    interval = f"[{low:.{digits}f}, {high:.{digits}f}]"
    return f"{mean:.{digits}f} {{\\scriptsize {interval}}}"


def write_table(summary: pd.DataFrame, epsilon: float, out: Path) -> None:
    here = np.isclose(summary["epsilon"], epsilon) | (summary["column"] == "clean")
    at = summary[here]
    lines = [
        "\\begin{tabular}{l" + "rr" * len(COLUMNS) + "}",
        "\\toprule",
        " & "
        + " & ".join(
            f"\\multicolumn{{2}}{{c}}{{{name.capitalize()}}}" for name in COLUMNS
        )
        + " \\\\",
        "".join(
            f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(COLUMNS))
        ),
        "Controller" + " & Cost & ENS" * len(COLUMNS) + " \\\\",
        "\\midrule",
    ]
    for fam in FAMILIES:
        if fam not in set(at["family"]):
            continue
        cells = []
        for column in COLUMNS:
            row = at[(at["family"] == fam) & (at["column"] == column)]
            cells.append(_cell(row, "operating_cost_per_day", 1))
            ens = _cell(row, "unserved_kwh", 1)
            if not row.empty:
                ens = _shade(row["unserved_kwh_mean"].iloc[0]) + ens
            cells.append(ens)
        lines.append(f"{LABELS[fam]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def design_budget_rows(means: pd.DataFrame) -> pd.DataFrame:
    """
    Robust MPC design budgets side by side, each under its costliest attack
    among those every design faced: the scripted attacks and the attackers
    trained against the robust MPC. Clean runs carry budget 0.
    """
    shared = means["attack"].isin(["none", *SCRIPTED]) | (
        means["attack"].map(attack_target) == "mpc_robust"
    )
    rows = means[shared & means["controller"].isin(ROBUST_DESIGNS)]
    idx = rows.groupby(["controller", "epsilon"])["total_cost_per_day"].idxmax()
    picked = rows.loc[idx].copy()
    picked["design_budget"] = picked["controller"].map(ROBUST_DESIGNS)
    return picked.sort_values(["design_budget", "epsilon"])


def write_design_table(rows: pd.DataFrame, out: Path) -> None:
    budgets = sorted(rows["epsilon"].unique())
    lines = [
        "\\begin{tabular}{l" + "r" * (1 + len(budgets)) + "}",
        "\\toprule",
        f" & Clean & \\multicolumn{{{len(budgets)}}}{{c}}{{ENS at attack budget $\\varepsilon$}} \\\\",
        f"\\cmidrule(lr){{3-{2 + len(budgets)}}}",
        "Design budget $\\varepsilon_r$ & cost & "
        + " & ".join("0" if b == 0 else f"{b:g}" for b in budgets)
        + " \\\\",
        "\\midrule",
    ]
    for design, group in rows.groupby("design_budget"):
        clean = group[group["epsilon"] == 0]["operating_cost_per_day"].iloc[0]
        ens = " & ".join(
            f"{_shade(value)}{value:.1f}" for value in group["unserved_kwh"]
        )
        label = "0 (MPC)" if design == 0 else f"{design:g}"
        lines.append(f"{label} & {clean:.1f} & {ens} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_design.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def write_price_table(rows: pd.DataFrame, out: Path) -> None:
    grid = rows.pivot(index="family", columns="price", values="total_cost_per_day")
    lines = [
        "\\begin{tabular}{l" + "r" * len(grid.columns) + "}",
        "\\toprule",
        "Controller & " + " & ".join(f"\\${p:g}" for p in grid.columns) + " \\\\",
        "\\midrule",
    ]
    for fam in [f for f in FAMILIES if f in grid.index]:
        cells = " & ".join(f"{value:.1f}" for value in grid.loc[fam])
        lines.append(f"{LABELS[fam]} & {cells} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_price.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def seed_rows(means: pd.DataFrame) -> pd.DataFrame:
    """Energy not served of every SAC policy, clean and under its costliest attack at each budget."""
    rows = means[means["family"].isin(["rl", "rl_adv"])]
    idx = rows.groupby(["controller", "epsilon"])["total_cost_per_day"].idxmax()
    picked = rows.loc[idx].copy()
    picked["seed"] = picked["controller"].map(training_seed)
    return picked.sort_values(["seed", "family", "epsilon"])


def write_seed_table(rows: pd.DataFrame, out: Path) -> None:
    budgets = sorted(rows["epsilon"].unique())
    families = ["rl", "rl_adv"]
    head = " & ".join("0" if b == 0 else f"{b:g}" for b in budgets)
    lines = [
        "\\begin{tabular}{l" + "r" * (len(families) * len(budgets)) + "}",
        "\\toprule",
        " & "
        + " & ".join(
            f"\\multicolumn{{{len(budgets)}}}{{c}}{{{LABELS[f]}}}" for f in families
        )
        + " \\\\",
        "".join(
            f"\\cmidrule(lr){{{2 + i * len(budgets)}-{1 + (i + 1) * len(budgets)}}}"
            for i in range(len(families))
        ),
        f"Seed & {head} & {head} \\\\",
        "\\midrule",
    ]
    for seed, group in rows.groupby("seed"):
        cells = [
            f"{_shade(value)}{value:.0f}"
            for fam in families
            for value in group[group["family"] == fam]["unserved_kwh"]
        ]
        lines.append(f"{seed} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_seeds.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Figures


def _style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_budget(summary: pd.DataFrame, out: Path) -> None:
    """Energy not served and operating cost under the strongest attack found, against the budget."""
    rows = summary[summary["column"].isin(["clean", "strongest"])]

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
    panels = [
        ("unserved_kwh", "Energy not served\n(kWh per 30 days)"),
        ("operating_cost_per_day", "Operating cost\n(\\$ per day)"),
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
    axes[0].set_ylim(bottom=0)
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
    parser.add_argument("--results", type=Path, default=Path("results/main"))
    parser.add_argument("--out", type=Path, default=Path("paper/generated"))
    parser.add_argument("--epsilon", type=float, default=0.1, help="Reference budget.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    episodes = load(args.results)
    means = scenario_means(episodes)
    means.to_csv(args.out / "scenario_means.csv", index=False)
    summary = family_summary(means, episodes)
    summary.to_csv(args.out / "family_summary.csv", index=False)
    write_table(summary, args.epsilon, args.out)
    plot_budget(summary, args.out)
    designs = design_budget_rows(means)
    if designs["controller"].nunique() == len(ROBUST_DESIGNS):
        designs.to_csv(args.out / "design_budget.csv", index=False)
        write_design_table(designs, args.out)
    seeds = seed_rows(means)
    if not seeds.empty:
        seeds.to_csv(args.out / "sac_seeds.csv", index=False)
        write_seed_table(seeds, args.out)
    plot_transfer(means, args.epsilon, args.out)
    prices = lost_load_rows(means, args.epsilon)
    prices.to_csv(args.out / "lost_load_price.csv", index=False)
    write_price_table(prices, args.out)
    curves = args.results / "learning_curves.csv"
    if curves.exists():
        plot_curves(pd.read_csv(curves), args.out)
    print(f"Wrote tables and figures to {args.out}")


if __name__ == "__main__":
    main()
