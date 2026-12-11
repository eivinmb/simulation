"""Static figure for the report: paths with single and double integrators."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_simulation import run

HERE = Path(__file__).resolve().parent
SETUPS = HERE / "egersted_paperet"
OUTPUT = HERE.parent / "Images" / "paths_single_double.pdf"


def carried(time, log):
    start = next(t for t, name, (_, after) in log if after == "collaborative_act")
    end = next(t for t, name, (before, _) in log if before == "collaborative_act")
    return (time >= start) & (time <= end)


def draw(ax, setup, title):
    time, positions, _, log, data = run(str(SETUPS / setup))
    ax.axvspan(-2, 2, color="tab:blue", alpha=0.15, label="water")
    ax.plot(*positions["hare"].T, color="tab:red", label="rabbit")
    ax.plot(*positions["turtle"].T, color="tab:green", label="turtle")
    ride = positions["hare"][carried(time, log)]
    ax.plot(*ride.T, color="black", lw=2.5, ls="--", label="rabbit carried")
    for name, color in (("hare", "tab:red"), ("turtle", "tab:green")):
        ax.plot(*data[name]["initial_position"], "o", color=color)
        ax.plot(*data[name]["goal_position"], "*", color=color, ms=11)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("$x$")
    ax.set_ylim(-2.5, 0.5)


OUTPUT.parent.mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
draw(axes[0], "egersted.json", "Single integrator")
draw(axes[1], "egersted_double.json", "Double integrator")

_, stuck, _, _, _ = run(str(SETUPS / "egersted_double_paper_trigger.json"))
axes[1].plot(
    *stuck["hare"][-1], "X", color="black", ms=9,
    label="rabbit stops (original trigger)",
)
axes[0].set_ylabel("$y$")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(OUTPUT, bbox_inches="tight")
fig.savefig(OUTPUT.with_suffix(".png"), dpi=180, bbox_inches="tight")
