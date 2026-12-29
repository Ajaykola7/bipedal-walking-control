"""The linear inverted pendulum: a point mass kept at a fixed height above feet that push on the ground.

With the centre of mass c at height h and the feet's push centred at the point p on the ground (the zero-moment
point, ZMP), the horizontal motion is  c'' = w^2 (c - p),  w = sqrt(g / h),  on each horizontal axis separately.
The ZMP can only be where a foot is. That one constraint is what makes walking hard.

The combination  x = c + c' / w  is the capture point (also called the divergent component of motion): the place
to put the ZMP to come to rest. It obeys  x' = w (x - p):  it runs away from the ZMP, and the centre of mass
follows it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass(frozen=True)
class Robot:
    height: float = 0.80            # of the centre of mass, m
    foot_length: float = 0.22
    foot_width: float = 0.12
    step_time: float = 0.6          # each foot is on the ground alone for this long
    stance_width: float = 0.20      # between the feet's centres when walking normally
    reach: float = 0.45             # how far forward or back the next foot can be put from the one standing
    width_least: float = 0.12       # the feet's centres can be no closer sideways than this (no crossing over)
    width_most: float = 0.40

    @property
    def omega(self):
        return float(np.sqrt(G / self.height))

    @property
    def half_foot(self):
        return np.array([self.foot_length / 2, self.foot_width / 2])


def advance(c, v, p, omega, dt):
    """The centre of mass after `dt` with the ZMP held at p: the exact solution, not a numerical step."""
    ch, sh = np.cosh(omega * dt), np.sinh(omega * dt)
    return p + (c - p) * ch + v / omega * sh, (c - p) * omega * sh + v * ch


def capture_point(c, v, omega):
    return c + v / omega
