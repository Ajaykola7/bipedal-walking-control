"""Keeping a walk going when it is disturbed: push back through the foot, and when that is not enough, step.

The capture point x runs away from the ZMP p:  x' = w (x - p).  Feedback puts the ZMP on the far side of the
capture point's error,  p = p_plan + (1 + k / w) (x - x_plan),  which shrinks the error as e^(-k t). But the ZMP
cannot leave the foot. Once the command is clipped at the foot's edge the error grows again, and the only thing
left to change is where the next foot goes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import model, plan


@dataclass
class Run:
    fell: bool = False
    time: list = field(default_factory=list)
    com: list = field(default_factory=list)
    capture: list = field(default_factory=list)
    zmp: list = field(default_factory=list)
    wanted: list = field(default_factory=list)       # the ZMP asked for before clipping to the foot
    feet: list = field(default_factory=list)         # (time, centre, side) of each phase as it was walked
    clipped: float = 0.0                             # seconds spent with the ZMP held at the foot's edge


def reachable(robot, standing, side, wanted):
    """The nearest place to `wanted` that the swinging foot can reach from the foot at `standing`."""
    out = np.array(wanted, dtype=float)
    out[0] = np.clip(out[0], standing[0] - robot.reach, standing[0] + robot.reach)
    apart = np.clip(side * (standing[1] - out[1]), robot.width_least, robot.width_most)   # the swing foot stays on its own side
    out[1] = standing[1] - side * apart
    return out


def simulate(robot, phases, push=None, stepping=True, gain=3.0, dt=0.005, settle=2.0, lag=0.0, commit=0.1):
    """Walk the plan. `push` is (time, change in velocity as a 2-vector): a shove that takes no time.

    With `stepping`, the foot about to land is moved to where the capture point is predicted to be at touchdown,
    as far as the leg can reach, until `commit` seconds before it lands: after that it lands where it was last
    aimed. `lag` is the time constant with which the real ZMP follows the commanded one.
    """
    omega = robot.omega
    phases = list(phases)
    phases.append(plan.Phase(phases[-1].zmp, settle, phases[-1].lo, phases[-1].hi, phases[-1].side))
    starts = plan.capture_path(phases, omega)
    c = starts[0].copy()
    v = np.zeros(2)
    out = Run()
    now, pushed = 0.0, push is None
    applied = None
    k_p = 1.0 + gain / omega
    for index, phase in enumerate(phases):
        ticks = int(round(phase.duration / dt))
        can_step = stepping and phase.side != 0 and index + 1 < len(phases) and phases[index + 1].side != 0
        end_planned = starts[index + 1] if index + 1 < len(phases) else phase.zmp
        shift = np.zeros(2)                           # how far everything after this phase is to be moved
        out.feet.append((now, phase.zmp.copy(), phase.side))
        if applied is None:
            applied = phase.zmp.copy()
        for tick in range(ticks):
            if not pushed and now >= push[0] - 1e-9:
                v = v + np.asarray(push[1], dtype=float)
                pushed = True
            left = (ticks - tick) * dt
            x = model.capture_point(c, v, omega)
            # The capture point this phase should have now, given where the rest of the walk has been moved to.
            x_plan = phase.zmp + (end_planned + shift - phase.zmp) * np.exp(-omega * left)
            wanted = phase.zmp + k_p * (x - x_plan)
            p = np.clip(wanted, phase.lo, phase.hi)
            if can_step and left > commit + 1e-9:
                # Where will the capture point be at touchdown under this same clipped feedback? Step there.
                landing = predict(x, phase, end_planned + shift, left, omega, k_p, dt)
                target = phases[index + 1].zmp + (landing - end_planned)
                foot = reachable(robot, phase.zmp, phase.side, target)
                shift = foot - phases[index + 1].zmp
            if lag > 0.0:
                applied = applied + (p - applied) * (1.0 - np.exp(-dt / lag))
                applied = np.clip(applied, phase.lo, phase.hi)
            else:
                applied = p
            out.time.append(now)
            out.com.append(c.copy())
            out.capture.append(x.copy())
            out.zmp.append(applied.copy())
            out.wanted.append(wanted.copy())
            out.clipped += dt * float(np.any(np.abs(wanted - p) > 1e-9))
            c, v = model.advance(c, v, applied, omega, dt)
            now += dt
            if np.abs(model.capture_point(c, v, omega) - phase.zmp).max() > 1.0:     # far beyond any step: down
                out.fell = True
                return finish(out)
        if can_step and np.abs(shift).max() > 0.0:    # touchdown: the rest of the walk moves with the foot
            for later in range(index + 1, len(phases)):
                phases[later] = phases[later].moved(shift)
            starts = plan.capture_path(phases, omega)
    final = phases[-1]
    out.fell = bool(np.abs(model.capture_point(c, v, omega) - final.zmp).max() > 0.05 or np.abs(v).max() > 0.05)
    return finish(out)


def predict(x, phase, end_planned, left, omega, k_p, dt):
    """The capture point at the end of the phase, if the clipped feedback law is followed until then."""
    x = x.copy()
    for tick in range(int(round(left / dt))):
        remaining = left - tick * dt
        x_plan = phase.zmp + (end_planned - phase.zmp) * np.exp(-omega * remaining)
        p = np.clip(phase.zmp + k_p * (x - x_plan), phase.lo, phase.hi)
        x = p + (x - p) * np.exp(omega * dt)
    return x


def finish(out):
    for name in ("time", "com", "capture", "zmp", "wanted"):
        setattr(out, name, np.array(getattr(out, name)))
    return out


def largest_push(robot, phases, when, direction, low=0.0, high=3.0, resolution=0.005, **options):
    """The largest sudden change of velocity along `direction`, at time `when`, that the walk survives."""
    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    if simulate(robot, phases, (when, high * direction), **options).fell is False:
        return high
    while high - low > resolution:
        middle = (low + high) / 2
        if simulate(robot, phases, (when, middle * direction), **options).fell:
            high = middle
        else:
            low = middle
    return low
