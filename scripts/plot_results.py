"""Regenerate public figures from aggregate CSV files only.

Usage: python scripts/plot_results.py
No raw dataset, per-record prediction, checkpoint, or GPU is needed.
"""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"
MODES = ("full", "last4", "last2")
DISPLAY = {"full": "Full", "last4": "Last4", "last2": "Last2"}
COLORS = {"full": "#0072B2", "last4": "#D55E00", "last2": "#009E73"}
GIB = 1024 ** 3
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.hashsalt": "codebert-pymeta-public-v1",
    "savefig.facecolor": "white",
})


def read(path):
    with (RESULTS / path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    svg_path = OUT / f"{name}.svg"
    fig.savefig(svg_path, bbox_inches="tight", metadata={"Date": None})
    svg_path.write_bytes(svg_path.read_bytes().replace(b"\r\n", b"\n"))
    fig.savefig(OUT / f"{name}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def values(rows, mode, field, scale=1):
    return [float(r[field]) / scale for r in rows if r["mode"] == mode]


def points_and_mean(ax, rows, field, ylabel, scale=1, ylim=None):
    for x, mode in enumerate(MODES):
        ys = values(rows, mode, field, scale)
        ax.scatter([x - .12, x, x + .12], ys, color=COLORS[mode],
                   s=34, alpha=.8, zorder=3)
        mean = statistics.mean(ys)
        sd = statistics.stdev(ys)
        ax.errorbar(x, mean, yerr=sd, fmt="_", markersize=16,
                    color="#222222", capsize=5, linewidth=1.4, zorder=4)
    ax.set_xticks(range(3), [DISPLAY[m] for m in MODES])
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#dddddd", linewidth=.7)
    ax.set_axisbelow(True)


def test_f1(rows):
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    points_and_mean(ax, rows, "test_macro_f1", "Held-out test macro F1", ylim=(0, .40))
    ax.set_title("Held-out classification performance", loc="left", weight="bold")
    ax.text(0, -.24, "Dots: three fresh confirmation seeds   |   Black mark: mean ± sample SD",
            transform=ax.transAxes, color="#555555", fontsize=8)
    save(fig, "test_macro_f1")


def memory_compute(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    points_and_mean(axes[0], rows, "train_peak_allocated_bytes",
                    "Peak allocated GPU memory (GiB)", GIB, (0, 5.3))
    points_and_mean(axes[1], rows, "compute_seconds_per_update",
                    "Synchronized compute per update (s)", 1, (0, .8))
    fig.suptitle("Training resource use at the fixed update budget", x=.06,
                 ha="left", weight="bold")
    save(fig, "memory_compute")


def memory_tradeoff(rows):
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        x = [float(r["train_peak_allocated_bytes"]) / GIB for r in subset]
        y = [float(r["test_macro_f1"]) for r in subset]
        ax.scatter(x, y, s=45, alpha=.6, color=COLORS[mode])
        ax.scatter(statistics.mean(x), statistics.mean(y), s=120,
                   color=COLORS[mode], edgecolor="#222222", linewidth=1,
                   label=DISPLAY[mode], zorder=3)
    ax.set(xlabel="Peak allocated training memory (GiB)",
           ylabel="Held-out test macro F1", xlim=(0, 5.3), ylim=(.18, .39))
    ax.set_title("Memory and classification trade-off", loc="left", weight="bold")
    ax.grid(color="#dddddd", linewidth=.7)
    ax.legend(frameon=False)
    save(fig, "memory_performance")


def learning_rates(rows):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mode in MODES:
        subset = sorted((r for r in rows if r["mode"] == mode),
                        key=lambda r: float(r["learning_rate"]))
        x = [float(r["learning_rate"]) for r in subset]
        y = [float(r["best_validation_macro_f1"]) for r in subset]
        ax.plot(x, y, marker="o", linewidth=1.7, color=COLORS[mode], label=DISPLAY[mode])
        collapsed = [r for r in subset if r["finite_loss_prediction_collapse"] == "true"]
        ax.scatter([float(r["learning_rate"]) for r in collapsed],
                   [float(r["best_validation_macro_f1"]) for r in collapsed],
                   marker="x", s=100, linewidth=2, color=COLORS[mode])
    ax.set_xscale("log")
    ax.set_xticks([1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 4e-4],
                  ["1e-5", "2e-5", "5e-5", "1e-4", "2e-4", "4e-4"])
    ax.set(xlabel="Learning rate (one tuning seed)", ylabel="Best validation macro F1")
    ax.set_title("Learning-rate sensitivity", loc="left", weight="bold")
    ax.grid(axis="y", color="#dddddd", linewidth=.7)
    ax.legend(frameon=False)
    ax.text(0, -.25, "× marks finite-loss, single-class final predictions; no cause is inferred",
            transform=ax.transAxes, fontsize=8, color="#555555")
    save(fig, "learning_rate_sensitivity")


def validation_curves(rows):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9), sharey=True)
    styles = {20261124: ("-", "o"), 20261125: ("--", "s"),
              20261126: (":", "^")}
    for ax, mode in zip(axes, MODES):
        for seed, (line_style, marker) in styles.items():
            subset = sorted((r for r in rows if r["mode"] == mode
                             and r["stage"] == "confirmation" and int(r["seed"]) == seed),
                            key=lambda r: int(r["update"]))
            ax.plot([int(r["update"]) for r in subset],
                    [float(r["macro_f1"]) for r in subset],
                    color=COLORS[mode], linestyle=line_style, marker=marker,
                    markevery=10, markersize=3.4, linewidth=1.45,
                    label=f"Seed {seed}")
        for target, line_style in ((.2, "--"), (.3, ":")):
            ax.axhline(target, color="#666666", linestyle=line_style, linewidth=.9)
        ax.set(xlabel="Committed optimizer updates", title=DISPLAY[mode],
               xlim=(0, 6050), ylim=(0, .39))
        ax.grid(axis="y", color="#eeeeee", linewidth=.6)
    axes[0].set_ylabel("Validation macro F1")
    seed_handles = [plt.Line2D([], [], color="#444444", linestyle=style[0],
                               marker=style[1], markersize=4, label=f"Seed {seed}")
                    for seed, style in styles.items()]
    target_handles = [plt.Line2D([], [], color="#666666", linestyle=line_style,
                                 linewidth=.9, label=f"Target {target:.2f}")
                      for target, line_style in ((.2, "--"), (.3, ":"))]
    fig.legend(handles=seed_handles + target_handles, loc="lower center",
               ncol=5, frameon=False, fontsize=8)
    fig.suptitle("Confirmation validation learning curves (65 evaluations per run)",
                 x=.065, y=.995, ha="left", weight="bold")
    fig.subplots_adjust(top=.81, bottom=.20, wspace=.12)
    save(fig, "validation_learning_curves")


def time_to_target(rows):
    targets = (.2, .3, .4, .5)
    seeds = (20261124, 20261125, 20261126)
    markers = {20261124: "o", 20261125: "s", 20261126: "^"}
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8), sharex=True)
    for ax, target in zip(axes.flat, targets):
        selected = {(r["mode"], int(r["seed"])): r for r in rows
                    if math.isclose(float(r["target"]), target)}
        if len(selected) != 9:
            raise ValueError(f"incomplete target outcomes for {target}")
        if target >= .4:
            ax.text(.5, .52, f"No seed reached {target:.2f}",
                    transform=ax.transAxes, ha="center", va="center", fontsize=11)
            ax.text(.5, .41, "0/3 for Full, Last4, and Last2",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=8, color="#555555")
        else:
            for seed in seeds:
                reached = []
                for x, mode in enumerate(MODES):
                    row = selected[mode, seed]
                    if row["status"] == "reached":
                        reached.append((float(row["operational_seconds"]) / 60, x))
                if len(reached) > 1:
                    ax.plot([point[0] for point in reached],
                            [point[1] for point in reached],
                            color="#999999", linewidth=.8, zorder=1)
            for x, mode in enumerate(MODES):
                reached_seeds = []
                missing = []
                for seed in seeds:
                    row = selected[mode, seed]
                    if row["status"] == "reached":
                        minutes = float(row["operational_seconds"]) / 60
                        ax.scatter(minutes, x, color=COLORS[mode],
                                   marker=markers[seed], s=54, zorder=3)
                        reached_seeds.append(seed)
                    else:
                        missing.append(seed)
                note = f"{len(reached_seeds)}/3 reached"
                if missing:
                    note += "; " + ", ".join(str(seed)[-2:] for seed in missing) + " unreached"
                ax.text(77, x, note, va="center", fontsize=8, color="#333333")
        ax.set(yticks=range(3), yticklabels=[DISPLAY[m] for m in MODES],
               title=f"Validation macro F1 ≥ {target:.2f}",
               xlim=(0, 110), ylim=(-.5, 2.5))
        ax.grid(axis="x", color="#eeeeee", linewidth=.7)
    for ax in axes[-1]:
        ax.set_xlabel("Minutes to qualifying scheduled validation")
    handles = [plt.Line2D([], [], linestyle="", marker=markers[seed],
                          color="#444444", label=str(seed), markersize=6)
               for seed in seeds]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               title="Paired confirmation seed")
    fig.suptitle("Time to matched validation performance", x=.07, y=.99,
                 ha="left", weight="bold")
    fig.subplots_adjust(top=.86, bottom=.15, left=.12, right=.98,
                        hspace=.42, wspace=.22)
    save(fig, "time_to_target")


def fixed_budget_duration(rows):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    points_and_mean(ax, rows, "committed_history_seconds",
                    "Committed-history training duration (min)", 60, (0, 115))
    ax.set_title("Training duration for 6,050 updates", loc="left", weight="bold")
    save(fig, "fixed_budget_duration")


def main():
    confirmation = read("confirmation/confirmation_runs.csv")
    tuning = read("tuning/tuning_only.csv")
    targets = read("confirmation/targets.csv")
    curves = read("validation_curves.csv")
    assert len(confirmation) == 9 and len(tuning) == 18 and len(curves) == 27 * 65
    test_f1(confirmation)
    memory_compute(confirmation)
    memory_tradeoff(confirmation)
    learning_rates(tuning)
    validation_curves(curves)
    time_to_target(targets)
    fixed_budget_duration(confirmation)
    print(f"Generated 7 SVG and 7 PNG figures in {OUT}")


if __name__ == "__main__":
    main()

