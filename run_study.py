"""Every experiment in the README. About 3 minutes.

    python3 run_study.py               # writes results/study.json
    python3 run_study.py --quick       # coarser push search, fewer cases

Planning: how far ahead preview control must see, how its plan compares with the capture-point plan, and what a
wrong centre-of-mass height does to it. Balance: the largest shove survived, by direction, by when in the step it
comes, with and without changing where the next foot lands, and with a slow ankle.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from walk import balance, model, plan, preview

ROOT = pathlib.Path(__file__).resolve().parent
DT = 0.005
DIRECTIONS = {"forward": (1, 0), "backward": (-1, 0), "towards the swinging foot": (0, 1), "towards the standing foot": (0, -1)}


def planning(robot):
    phases = plan.walk(robot)
    reference = plan.zmp_reference(phases, DT)
    by_capture = plan.com_reference(phases, robot.omega, DT)
    changes = np.flatnonzero(np.abs(np.diff(reference, axis=0)).max(1) > 1e-9) + 1
    near = np.zeros(len(reference), dtype=bool)                  # within 0.1 s of a change of foot
    for tick in changes:
        near[max(0, tick - 20):tick + 20] = True
    out = {"by_horizon": {}, "by_height_error": {}}
    for horizon in (0.2, 0.4, 0.6, 0.8, 1.2, 1.6, 2.4):
        com, zmp = zip(*(preview.follow(reference[:, axis], robot.height, DT, horizon) for axis in (0, 1)))
        error = np.linalg.norm(np.column_stack(zmp) - reference, axis=1)
        out["by_horizon"][str(horizon)] = {
            "zmp_error_rms_mm": float(1000 * np.sqrt(np.mean(error ** 2))),
            "zmp_error_away_from_changes_mm": float(1000 * error[~near].max()),
            "com_differs_from_capture_plan_mm": float(1000 * np.linalg.norm(np.column_stack(com) - by_capture, axis=1).max())}
    for wrong in (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2):
        zmp = [preview.follow(reference[:, axis], robot.height * (1 + wrong), DT, 1.6, model_height=robot.height)[1] for axis in (0, 1)]
        ideal = [preview.follow(reference[:, axis], robot.height, DT, 1.6)[1] for axis in (0, 1)]
        out["by_height_error"][str(wrong)] = {"zmp_moves_by_mm": float(1000 * np.linalg.norm(np.column_stack(zmp) - np.column_stack(ideal), axis=1).max())}
    # How long the smooth ZMP of the preview plan spends off the standing foot at each change of foot.
    zmp = np.column_stack([preview.follow(reference[:, axis], robot.height, DT, 1.6)[1] for axis in (0, 1)])
    ticks = np.cumsum([0] + [int(round(phase.duration / DT)) for phase in phases])
    outside = 0
    for phase, begin, end in zip(phases, ticks[:-1], ticks[1:]):
        if phase.side != 0:
            outside += int(np.any((zmp[begin:end] < phase.lo - 1e-9) | (zmp[begin:end] > phase.hi + 1e-9), axis=1).sum())
    out["seconds_off_the_standing_foot_per_step"] = outside * DT / sum(phase.side != 0 for phase in phases)
    return out


def pushes(robot, resolution):
    phases = plan.walk(robot)
    standing = plan.stand(robot, side=-1)                        # on the right foot, like the step that gets pushed
    out = {"standing": {}, "walking": {}, "by_lag": {}, "theory": {}}
    for name, direction in DIRECTIONS.items():
        along = robot.half_foot[0] if direction[0] else robot.half_foot[1]
        out["theory"][name] = float(robot.omega * along)         # the capture point must stay over the foot
        out["standing"][name] = balance.largest_push(robot, standing, 0.5, direction, stepping=False, resolution=resolution)
    step = 4                                                     # the fourth step, standing on the right foot
    begin = phases[0].duration + (step - 1) * robot.step_time
    assert phases[step].side == -1
    for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
        row = {}
        for name, direction in DIRECTIONS.items():
            when = begin + fraction * robot.step_time
            row[name] = {"ankle": balance.largest_push(robot, phases, when, direction, stepping=False, resolution=resolution),
                         "stepping": balance.largest_push(robot, phases, when, direction, stepping=True, resolution=resolution)}
        out["walking"][str(fraction)] = row
        print(f"push {fraction:.0%} into the step:", {name: (round(v['ankle'], 3), round(v['stepping'], 3)) for name, v in row.items()}, flush=True)
    for lag in (0.0, 0.02, 0.05, 0.1, 0.2):
        when = begin + 0.3 * robot.step_time
        out["by_lag"][str(lag)] = {name: {"ankle": balance.largest_push(robot, phases, when, DIRECTIONS[name], stepping=False, lag=lag, resolution=resolution),
                                          "stepping": balance.largest_push(robot, phases, when, DIRECTIONS[name], stepping=True, lag=lag, resolution=resolution)}
                                   for name in ("forward", "towards the standing foot")}
        print(f"ankle lag {lag} s:", {name: (round(v['ankle'], 3), round(v['stepping'], 3)) for name, v in out["by_lag"][str(lag)].items()}, flush=True)
    return out


def example(robot):
    """One shove, walked three ways, for the figure."""
    phases = plan.walk(robot)
    when = phases[0].duration + 3 * robot.step_time + 0.3 * robot.step_time
    out = {"when": when, "push": [0.0, -0.27]}
    for name, options in (("no push", None), ("ankle", {"stepping": False}), ("stepping", {"stepping": True})):
        run = balance.simulate(robot, phases, None if options is None else (when, out["push"]), **(options or {}))
        out[name] = {"fell": run.fell, "time": run.time[::4].tolist(), "com": run.com[::4].tolist(), "capture": run.capture[::4].tolist(),
                     "feet": [[t, centre.tolist(), side] for t, centre, side in run.feet], "seconds_at_the_foot_edge": run.clipped}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results/study.json")
    arguments = parser.parse_args()
    robot = model.Robot()
    begin = time.time()
    results = {"robot": {"height": robot.height, "omega": robot.omega, "foot": [robot.foot_length, robot.foot_width], "step_time": robot.step_time,
                         "step_length": 0.25, "reach": robot.reach, "width": [robot.width_least, robot.stance_width, robot.width_most]},
               "planning": planning(robot)}
    print("planning:", json.dumps(results["planning"])[:900], flush=True)
    results["pushes"] = pushes(robot, 0.02 if arguments.quick else 0.005)
    results["example"] = example(robot)
    results["minutes"] = (time.time() - begin) / 60
    arguments.out.parent.mkdir(exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"done in {results['minutes']:.1f} minutes")


if __name__ == "__main__":
    main()
