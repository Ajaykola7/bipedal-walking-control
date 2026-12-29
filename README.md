# bipedal-walking-control

How a two-legged robot plans a walk and what it does when shoved, on the model that most humanoid controllers
start from: a point mass at a fixed height, pushed by feet that can only push from where they are.

Two controllers are built from scratch in NumPy. Preview control plans the centre of mass by looking ahead along
the footsteps. Capture-point feedback keeps the walk on its plan, first by pushing back through the standing foot
and then, when the foot is not big enough, by moving where the next foot lands. A simulation of the same model
measures how much each is worth: with the ankle alone this robot survives a forward shove of 0.38 m/s, exactly what
the theory says a 22 cm foot allows. Moving the next foot takes that to between 0.46 and 0.81 m/s, depending on
when in the step the shove comes.

## Results

![A shoved walk from above, with and without moving the next foot; planning error against how far ahead the planner
sees; the largest shove survived by direction and timing; and the same with a slow ankle](docs/overview.png)

The robot's centre of mass is 0.8 m up, its feet are 22 by 12 cm, and it takes 0.25 m steps of 0.6 s. A shove is
a sudden change in the velocity of the centre of mass; for a 60 kg robot, 0.38 m/s is an impulse of 23 N s.

**Planning by preview control**

| The planner sees ahead (s) | 0.2 | 0.4 | 0.6 | 0.8 | 1.2 | 1.6 | 2.4 |
|---|---|---|---|---|---|---|---|
| ZMP's typical distance from the plan (mm) | 645 | 320 | 161 | 82 | 25 | 15 | 14 |
| Centre of mass, furthest from the capture-point plan (mm) | 116 | 60 | 33 | 18 | 5.1 | 2.0 | 1.6 |

**The largest shove survived** (m/s), while walking, by when in the step it comes

| Shove | Ankle alone, any time | 10% | 30% | 50% | 70% | 90% |
|---|---|---|---|---|---|---|
| Forward | 0.38 | 0.50 | 0.57 | 0.66 | 0.81 | 0.46 |
| Backward | 0.38 | 0.81 | 1.03 | 1.36 | 1.87 | 0.66 |
| Sideways, towards the swinging foot | 0.21 | 0.32 | 0.38 | 0.47 | 0.61 | 0.25 |
| Sideways, towards the standing foot | 0.21 | 0.26 | 0.29 | 0.34 | 0.41 | 0.28 |

**With a slow ankle** (the real ZMP following the commanded one with a time constant; shove 30% into the step)

| Time constant | 0 | 20 ms | 50 ms | 100 ms | 200 ms |
|---|---|---|---|---|---|
| Forward, ankle alone | 0.38 | 0.33 | 0.25 | 0.11 | cannot walk |
| Forward, moving the next foot | 0.57 | 0.50 | 0.41 | 0.28 | cannot walk |

- **The planner must see about 1.6 s ahead.** The centre of mass has to start moving towards the next foot before
  the ZMP is due there. Seeing 0.4 s ahead, less than one step, the ZMP is typically 0.32 m from where it should
  be, well off a 12 cm foot. Past 1.6 s nothing more is gained, and what is left, 14 mm, is the ZMP taking a few
  hundredths of a second to cross between feet that this plan swaps in an instant.
- **Two methods, one walk.** Preview control gets there by optimal control with a window on the future. The
  capture-point plan is a closed formula worked backwards from the last footstep. With a long enough window their
  centre-of-mass paths differ by 2 mm at most.
- **The plan forgives a wrong height.** Planning for a centre of mass 10% higher or lower than it is moves the
  ZMP by 17 mm at most, a little over a quarter of the foot's half-width.
- **The ankle's limit is a formula, and the simulation lands on it.** Pushing back through the foot works while
  the capture point is over the foot. That gives a largest shove of the pendulum's rate, 3.50 per second, times
  the distance to the foot's edge: 0.385 m/s forward and 0.210 sideways. The simulation finds 0.384 and 0.208,
  standing or walking, whenever the shove comes.
- **Stepping is worth 1.3 to 4.9 times the ankle,** and when matters as much as where. The capture point's error
  grows eightfold over a 0.6 s step, so a shove early in the step has run a long way by the time the foot lands
  to catch it, and a shove at 70% has not. At 90% the foot is already committed to its spot, the next step has to
  do the catching, and the limit falls back to 0.46.
- **Towards the standing foot is the dangerous direction.** The swinging foot cannot cross the standing one, so
  it can only be brought closer, by 8 cm here, where on the other side it can go 20 cm wider. Backward shoves
  look easy for a similar reason and should not be read as more: the walk is going forward, which leaves 0.70 m
  of reach behind the standing foot and 0.20 m ahead of the planned step.
- **A slow ankle costs more than a small foot.** If the real ZMP lags the command by 50 ms, the ankle's limit
  drops by a third and stepping's by a quarter. At 100 ms the ankle alone holds 0.11 m/s. At 200 ms, still
  quicker than the pendulum's own 0.29 s, this robot cannot walk its plan even with nobody touching it.

In the figure's example a 0.27 m/s shove towards the standing foot holds the ZMP at the foot's edge until the
robot falls. With stepping, the foot in the air lands 8 cm nearer the standing one, the next lands 28 cm wide, and
the walk finishes 0.30 m to the side of where it was going.

## How it works

1. **The model** ([`walk/model.py`](walk/model.py)). With the centre of mass c at height h and the feet's push
   centred at p, the zero-moment point (ZMP), each horizontal axis obeys c'' = w² (c - p) with w² = g / h. The ZMP
   can be anywhere under a foot that is on the ground and nowhere else. Steps are advanced by the exact solution.
2. **Preview control** ([`walk/preview.py`](walk/preview.py); Kajita et al., 2003). A linear-quadratic regulator
   on a cart-table model, with an integrator on the ZMP error and one gain for each future sample of the planned
   ZMP that it may see. It is written in terms of the difference between the plan ahead and the plan now, so
   that a plan which never changes is held exactly whatever the window.
3. **The capture point** ([`walk/plan.py`](walk/plan.py)) is x = c + c' / w: the place to put the ZMP to come to
   rest. It runs away from the ZMP as x' = w (x - p). Working backwards from the last footstep gives where it
   should be at the start of every step.
4. **Balance** ([`walk/balance.py`](walk/balance.py)). The ZMP is put on the far side of the capture point's
   error, p = p_plan + (1 + k / w)(x - x_plan), which shrinks the error as e^(-kt), and is then clipped to the
   foot. Each tick the controller also predicts where the capture point will be at touchdown under that clipped
   law and aims the swinging foot to meet it, within the leg's reach, until 0.1 s before landing. The rest of the
   walk moves with the foot.
5. **The search** for the largest shove is a bisection on its size, to 0.005 m/s, over full simulated walks.

## Limits

- **A point mass, not a robot.** No legs, joints, torque limits or swinging-leg dynamics, and no use of the upper
  body's angular momentum, which real robots and people also use to balance.
- **The swinging foot can be re-aimed for free** until 0.1 s before it lands. A real leg needs time and torque to
  change course, so the gains from stepping here are an upper bound for this model.
- **Step timing is fixed.** Landing the foot sooner is a third way to recover and is not used.
- **Feet change over in an instant.** There is no phase with both feet down between steps.
- **Shoves take no time, and the robot knows its own state exactly.** No sensor noise, delay or estimation.
- **The slow ankle is a first-order lag.** It stands in for the whole chain from torque command to ground force.
- **Flat ground, and the two horizontal axes treated separately.**

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 run_study.py               # about 2 minutes; --quick for a coarser search
python3 scripts/plot.py
```

## Tests

24 tests. The pendulum: rest stays rest; two short steps equal one long one; its own equation; the capture point
running from the ZMP and stopping a robot that steps on it. The plan: feet alternating and moving forward; the
capture path joining up and ending at rest; the planned centre of mass being what the pendulum does; moving a
phase. Preview control: the cart-table model; a stable loop that looks less at what is further off; a constant
plan held exactly wherever the origin is; the centre of mass leaving before the ZMP, only if it can see far
enough; agreement with the capture-point plan; a wrong height in proportion. Balance: an undisturbed walk never
needing the foot's edge; the standing limit at the theoretical value in four directions; the search bracketing it;
stepping saving a walk the ankle cannot; the standing-foot side being harder; reach limits; a committed foot not
re-aimed; a slow ankle surviving less; the touchdown prediction. The study: its example.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). Preview control is from Kajita et al., "Biped walking pattern generation by using
preview control of zero-moment point" (2003); the capture point from Pratt et al., "Capture point: a step toward
humanoid push recovery" (2006); its use for planning and feedback follows Englsberger et al. (2015).
