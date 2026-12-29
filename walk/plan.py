"""A walk as a list of phases, and the capture-point path that goes with it."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Phase:
    zmp: np.ndarray          # where the feet's push is centred during the phase
    duration: float
    lo: np.ndarray           # the support area: the ZMP can be anywhere in this box and nowhere else
    hi: np.ndarray
    side: int = 0            # +1 standing on the left foot, -1 on the right, 0 on both

    def moved(self, by):
        return replace(self, zmp=self.zmp + by, lo=self.lo + by, hi=self.hi + by)


def walk(robot, steps=8, length=0.25, wait=1.6, rest=1.2):
    """Stand on both feet for `wait` seconds, take `steps` steps of `length` starting with the right foot
    swinging, and stand on both for `rest` seconds.

    Feet change over in an instant: there is no time with both feet down between steps.
    """
    half, side_y = robot.half_foot, robot.stance_width / 2
    left, right = np.array([0.0, side_y]), np.array([0.0, -side_y])
    phases = [both(left, right, half, wait)]
    feet = {1: left, -1: right}
    side = 1                                            # the first step stands on the left foot
    for k in range(steps):
        stance = feet[side]
        phases.append(Phase(stance.copy(), robot.step_time, stance - half, stance + half, side))
        ahead = length if k < steps - 1 else 0.0        # the last step brings the feet together
        feet[-side] = np.array([stance[0] + ahead, -side * side_y])
        side = -side
    phases.append(both(feet[1], feet[-1], half, rest))
    return phases


def both(left, right, half, duration):
    """Standing on both feet: the support area is the box round the two."""
    return Phase((left + right) / 2, duration, np.minimum(left, right) - half, np.maximum(left, right) + half, 0)


def stand(robot, duration=4.0, side=1):
    """Standing still on one foot."""
    foot = np.array([0.0, side * robot.stance_width / 2])
    return [Phase(foot, duration, foot - robot.half_foot, foot + robot.half_foot, side)]


def capture_path(phases, omega):
    """Where the capture point should be at the start of each phase, if the ZMP sits at each phase's centre and
    the robot ends at rest over the last one. Worked out backwards from the end: with the ZMP fixed, the capture
    point moves away from it by a factor e^(w T) over a phase of length T."""
    starts = [None] * len(phases)
    end = phases[-1].zmp
    for k in range(len(phases) - 1, -1, -1):
        starts[k] = phases[k].zmp + (end - phases[k].zmp) * np.exp(-omega * phases[k].duration)
        end = starts[k]
    return starts


def zmp_reference(phases, dt):
    """The planned ZMP sampled every `dt`: one row per tick."""
    return np.vstack([np.tile(phase.zmp, (int(round(phase.duration / dt)), 1)) for phase in phases])


def com_reference(phases, omega, dt):
    """The centre of mass that follows the capture-point path exactly, sampled every `dt`. It starts at the path's
    first capture point with no speed."""
    starts = capture_path(phases, omega)
    c = starts[0].copy()
    out = []
    for phase, start in zip(phases, starts):
        for tick in range(int(round(phase.duration / dt))):
            out.append(c.copy())
            # c' = w (x - c) while the capture point x runs from the ZMP as e^(w t): solved exactly over one tick
            offset = (start - phase.zmp) * np.exp(omega * tick * dt)
            c = phase.zmp + offset * np.sinh(omega * dt) + (c - phase.zmp) * np.exp(-omega * dt)
    return np.array(out)
