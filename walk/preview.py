"""Preview control of the ZMP (Kajita et al., 2003): plan the centre of mass by looking ahead.

The centre of mass has to start moving before the ZMP is due to jump to the next foot, so a controller that tracks
a ZMP plan must see the plan's future. The model is a cart on a table: state (c, c', c''), input the jerk c''',
output the ZMP  p = c - (h / g) c''. The controller is a linear-quadratic regulator with an integrator on the ZMP
error and one gain for each future sample of the plan it is allowed to see.
"""

from __future__ import annotations

import numpy as np

from .model import G


def cart_table(height, dt):
    A = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    B = np.array([dt ** 3 / 6, dt * dt / 2, dt])
    C = np.array([1.0, 0.0, -height / G])
    return A, B, C


def gains(height, dt, horizon, error_weight=1.0, jerk_weight=1e-6):
    """The integral gain, the three state gains, and one preview gain per tick of `horizon` seconds."""
    A, B, C = cart_table(height, dt)
    wide = np.zeros((4, 4))                          # the ZMP error's running sum, then the state's change per tick
    wide[0, 0], wide[0, 1:], wide[1:, 1:] = 1.0, C @ A, A
    push = np.concatenate([[C @ B], B])
    Q = np.zeros((4, 4))
    Q[0, 0] = error_weight
    P = Q.copy()
    for _ in range(100_000):                         # the Riccati equation, iterated until it stops changing
        gain = (push @ P @ wide) / (jerk_weight + push @ P @ push)
        new = Q + wide.T @ P @ wide - np.outer(wide.T @ P @ push, gain)
        if np.abs(new - P).max() <= 1e-12 * np.abs(new).max():
            P = new
            break
        P = new
    scale = 1.0 / (jerk_weight + push @ P @ push)
    gain = scale * (push @ P @ wide)
    closed = wide - np.outer(push, gain)
    count = int(round(horizon / dt))
    ahead = np.zeros(count)
    carried = -closed.T @ P @ np.array([1.0, 0.0, 0.0, 0.0])
    for j in range(count):
        ahead[j] = -gain[0] if j == 0 else scale * (push @ carried)
        if j > 0:
            carried = closed.T @ carried
    return gain[0], gain[1:], ahead


def follow(reference, height, dt, horizon, model_height=None, **weights):
    """Track a ZMP plan on one axis. Returns the centre of mass and the ZMP that results, one value per tick.

    `model_height` is the height the controller believes; the robot's own is `height`. Past the end of the plan
    the controller sees the last value repeated.

    The law is written in terms of how far the state and the plan ahead are from the plan now. Over an endless
    window that is the same law, because the preview gains then sum to minus the position gain. Over a finite
    window it keeps two things true that would otherwise be lost: a plan that never changes is held exactly, and
    the answer does not depend on where the origin is.
    """
    believed = height if model_height is None else model_height
    integral, state_gain, ahead = gains(believed, dt, horizon, **weights)
    A, B, _ = cart_table(believed, dt)
    reference = np.asarray(reference, dtype=float)
    padded = np.concatenate([reference, np.full(len(ahead) + 1, reference[-1])])
    state = np.array([reference[0], 0.0, 0.0])
    total, com, zmp = 0.0, [], []
    for k in range(len(reference)):
        believed_zmp = state[0] - believed / G * state[2]
        com.append(state[0])
        zmp.append(state[0] - height / G * state[2])           # what the ground feels, at the robot's real height
        total += believed_zmp - reference[k]
        here = np.array([reference[k], 0.0, 0.0])
        jerk = -integral * total - state_gain @ (state - here) - ahead @ (padded[k + 1:k + 1 + len(ahead)] - reference[k])
        state = A @ state + B * jerk
    return np.array(com), np.array(zmp)
