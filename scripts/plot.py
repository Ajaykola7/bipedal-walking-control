"""The figure in the README, from results/study.json.

    python3 scripts/plot.py        (after run_study.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, RED, GREY, GREEN, ORANGE = "#1a73e8", "#d93025", "#5f6368", "#188038", "#f29900"
COLOURS = {"forward": BLUE, "backward": GREEN, "towards the swinging foot": ORANGE, "towards the standing foot": RED}


def top_view(axis, example, foot):
    """One shove walked two ways, seen from above."""
    for name, colour, label in (("stepping", BLUE, "moving the next foot: walks on"), ("ankle", RED, "pushing back through the foot only: falls")):
        run = example[name]
        com = np.array(run["com"])
        keep = np.abs(com[:, 1]) < 0.5
        axis.plot(com[keep, 0], com[keep, 1], color=colour, lw=1.8, label=label)
        if name == "stepping":
            for _, centre, side in run["feet"]:
                if side != 0:
                    axis.add_patch(Rectangle((centre[0] - foot[0] / 2, centre[1] - foot[1] / 2), foot[0], foot[1], fill=False, ec=colour, lw=1.2))
    for _, centre, side in example["no push"]["feet"]:
        if side != 0:
            axis.add_patch(Rectangle((centre[0] - foot[0] / 2, centre[1] - foot[1] / 2), foot[0], foot[1], fill=False, ec=GREY, lw=1.0, ls=":"))
    planned = np.array(example["no push"]["com"])
    axis.plot(planned[:, 0], planned[:, 1], color=GREY, lw=1.0, ls=":", label="the plan (feet dotted)")
    where = np.array(example["stepping"]["com"])[np.searchsorted(example["stepping"]["time"], example["when"])]
    axis.annotate("shove", where, where + np.array([0.0, 0.2]), arrowprops={"arrowstyle": "->", "color": "black"}, ha="center", fontsize=9)
    axis.set_aspect("equal")
    axis.set_xlim(-0.2, 2.0)
    axis.set_ylim(-0.55, 0.4)
    axis.set_xlabel("forward (m)")
    axis.set_ylabel("left (m)")
    axis.set_title(f"A sideways shove of {abs(example['push'][1]):.2f} m/s, seen from above")
    axis.legend(frameon=False, fontsize=8.5, loc="lower left")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/study.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    if not arguments.results.exists():
        raise SystemExit(f"{arguments.results} is missing: run `python3 run_study.py` first")
    results = json.loads(arguments.results.read_text())
    figure, ((above, window), (timing, slow)) = plt.subplots(2, 2, figsize=(13, 9))
    top_view(above, results["example"], results["robot"]["foot"])

    rows = results["planning"]["by_horizon"]
    seen = [float(key) for key in rows]
    window.plot(seen, [row["zmp_error_rms_mm"] for row in rows.values()], "o-", color=BLUE, label="ZMP: typical distance from the plan")
    window.plot(seen, [row["com_differs_from_capture_plan_mm"] for row in rows.values()], "s-", color=GREEN,
                label="centre of mass: furthest from the capture-point plan")
    window.axhline(1000 * results["robot"]["foot"][1] / 2, color=GREY, lw=1, ls="--")
    window.text(seen[-1], 1000 * results["robot"]["foot"][1] / 2 * 1.12, "half the foot's width", color=GREY, fontsize=8.5, ha="right")
    window.set_yscale("log")
    window.set_xlabel("how far ahead the planner sees (s)")
    window.set_ylabel("mm")
    window.set_title("Planning: the centre of mass has to leave early")
    window.legend(frameon=False, fontsize=9)

    pushes = results["pushes"]
    fractions = [float(key) for key in pushes["walking"]]
    for name, colour in COLOURS.items():
        timing.plot(fractions, [pushes["walking"][key][name]["stepping"] for key in pushes["walking"]], "o-", color=colour, label=name)
        timing.plot(fractions, [pushes["walking"][key][name]["ankle"] for key in pushes["walking"]], ":", color=colour)
    timing.set_xlabel("when the shove comes (fraction of the step done)")
    timing.set_ylabel("largest shove survived (m/s)")
    timing.set_ylim(0, None)
    timing.set_title("Balance: moving the next foot (lines) against the ankle alone (dotted)")
    timing.legend(frameon=False, fontsize=9, title="shove", title_fontsize=9)

    lags = [float(key) for key in pushes["by_lag"]]
    for name in ("forward", "towards the standing foot"):
        slow.plot([1000 * lag for lag in lags], [pushes["by_lag"][key][name]["stepping"] for key in pushes["by_lag"]], "o-", color=COLOURS[name], label=f"{name}, moving the foot")
        slow.plot([1000 * lag for lag in lags], [pushes["by_lag"][key][name]["ankle"] for key in pushes["by_lag"]], "o:", color=COLOURS[name], label=f"{name}, ankle alone")
    slow.set_xlabel("how slowly the real ZMP follows the commanded one (time constant, ms)")
    slow.set_ylabel("largest shove survived (m/s)")
    slow.set_ylim(0, None)
    slow.set_title("A slow ankle")
    slow.legend(frameon=False, fontsize=9)

    for axis in (above, window, timing, slow):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
