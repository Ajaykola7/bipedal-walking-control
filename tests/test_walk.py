import unittest

import numpy as np

import run_study
from walk import balance, model, plan, preview

ROBOT = model.Robot()
W = ROBOT.omega
DT = 0.005


class Pendulum(unittest.TestCase):
    def test_resting_over_the_zmp_stays_there(self):
        c, v = model.advance(np.array([0.3, -0.1]), np.zeros(2), np.array([0.3, -0.1]), W, 0.7)
        np.testing.assert_allclose(c, [0.3, -0.1], atol=1e-12)
        np.testing.assert_allclose(v, 0.0, atol=1e-12)

    def test_two_short_steps_equal_one_long_one(self):
        c, v, p = np.array([0.02, 0.0]), np.array([0.1, -0.2]), np.array([0.0, 0.05])
        once = model.advance(c, v, p, W, 0.3)
        twice = model.advance(*model.advance(c, v, p, W, 0.1), p, W, 0.2)
        np.testing.assert_allclose(once[0], twice[0], atol=1e-12)
        np.testing.assert_allclose(once[1], twice[1], atol=1e-12)

    def test_it_obeys_its_own_equation(self):
        c, v, p, h = 0.03, 0.2, 0.01, 1e-5
        ahead, behind = model.advance(c, v, p, W, h), model.advance(c, v, p, W, -h)
        self.assertAlmostEqual((ahead[0] - 2 * c + behind[0]) / h ** 2, W ** 2 * (c - p), places=3)
        self.assertAlmostEqual(ROBOT.omega, np.sqrt(9.81 / 0.8))

    def test_the_capture_point_runs_from_the_zmp_and_stops_a_robot_that_steps_on_it(self):
        c, v, p = 0.05, 0.3, 0.0
        x = model.capture_point(c, v, W)
        later = model.capture_point(*model.advance(c, v, p, W, 0.4), W)
        self.assertAlmostEqual(later - p, (x - p) * np.exp(W * 0.4))
        c, v = model.advance(c, v, x, W, 5.0)                    # put the ZMP on the capture point and wait
        self.assertAlmostEqual(c, x, places=6)
        self.assertAlmostEqual(v, 0.0, places=6)


class Plan(unittest.TestCase):
    def test_a_walk_alternates_feet_and_moves_forward(self):
        phases = plan.walk(ROBOT, steps=6, length=0.3)
        self.assertEqual([phase.side for phase in phases], [0, 1, -1, 1, -1, 1, -1, 0])
        np.testing.assert_allclose([phase.zmp[0] for phase in phases[1:-1]], [0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
        np.testing.assert_allclose([phase.zmp[1] for phase in phases[1:-1]], [0.1, -0.1, 0.1, -0.1, 0.1, -0.1])
        np.testing.assert_allclose(phases[-1].zmp, [1.5, 0.0])                       # the feet end side by side
        for phase in phases:
            self.assertTrue(np.all(phase.lo < phase.zmp) and np.all(phase.zmp < phase.hi))
        np.testing.assert_allclose(phases[1].hi - phases[1].lo, [0.22, 0.12])        # one foot
        np.testing.assert_allclose(phases[0].hi - phases[0].lo, [0.22, 0.32])        # both feet and the gap between

    def test_the_capture_path_joins_up_and_ends_at_rest(self):
        phases = plan.walk(ROBOT)
        starts = plan.capture_path(phases, W)
        for k, phase in enumerate(phases):
            end = phase.zmp + (starts[k] - phase.zmp) * np.exp(W * phase.duration)
            np.testing.assert_allclose(end, starts[k + 1] if k + 1 < len(phases) else phases[-1].zmp, atol=1e-9)
        np.testing.assert_allclose(starts[0], phases[0].zmp, atol=2e-3)              # and it starts almost at rest

    def test_the_planned_centre_of_mass_is_what_the_pendulum_does(self):
        phases = plan.walk(ROBOT)
        planned = plan.com_reference(phases, W, DT)
        reference = plan.zmp_reference(phases, DT)
        self.assertEqual(planned.shape, reference.shape)
        c, v = planned[0].copy(), np.zeros(2)
        for k in range(len(reference) - 1):
            c, v = model.advance(c, v, reference[k], W, DT)
            self.assertLess(np.abs(c - planned[k + 1]).max(), 1e-4)

    def test_moving_a_phase_moves_all_of_it(self):
        phase = plan.stand(ROBOT)[0].moved(np.array([0.5, -0.2]))
        np.testing.assert_allclose(phase.zmp, [0.5, -0.1])
        np.testing.assert_allclose(phase.hi - phase.lo, [0.22, 0.12])


class Preview(unittest.TestCase):
    def test_the_cart_table_gives_the_zmp(self):
        A, B, C = preview.cart_table(0.8, DT)
        state = np.array([0.1, 0.0, 2.0])
        self.assertAlmostEqual(C @ state, 0.1 - 0.8 / 9.81 * 2.0)
        np.testing.assert_allclose(A @ state + B * 6.0, [0.1 + 2.0 * DT ** 2 / 2 + DT ** 3, 2.0 * DT + 6.0 * DT ** 2 / 2, 2.0 + 6.0 * DT])

    def test_the_closed_loop_is_stable_and_looks_less_at_what_is_further_off(self):
        integral, state, ahead = preview.gains(0.8, DT, 1.6)
        A, B, C = preview.cart_table(0.8, DT)
        wide = np.zeros((4, 4))
        wide[0, 0], wide[0, 1:], wide[1:, 1:] = 1.0, C @ A, A
        closed = wide - np.outer(np.concatenate([[C @ B], B]), np.concatenate([[integral], state]))
        self.assertLess(np.abs(np.linalg.eigvals(closed)).max(), 1.0)
        self.assertEqual(len(ahead), 320)
        self.assertLess(abs(ahead[-1]), 0.01 * np.abs(ahead).max())                  # what is 1.6 s off hardly matters
        self.assertLess(abs(-ahead.sum() / state[0] - 1.0), 0.01)                    # the plan's future and the present position balance

    def test_a_constant_plan_is_held_exactly_and_moving_the_origin_moves_only_the_answer(self):
        com, zmp = preview.follow(np.full(600, 0.25), 0.8, DT, 1.6)
        np.testing.assert_allclose(com, 0.25, atol=1e-12)
        np.testing.assert_allclose(zmp, 0.25, atol=1e-12)
        reference = plan.zmp_reference(plan.walk(ROBOT), DT)[:, 1]
        for horizon in (0.4, 1.6):
            here, there = preview.follow(reference, 0.8, DT, horizon), preview.follow(reference + 7.0, 0.8, DT, horizon)
            np.testing.assert_allclose(there[0] - 7.0, here[0], atol=1e-8)
            np.testing.assert_allclose(there[1] - 7.0, here[1], atol=1e-8)

    def test_the_centre_of_mass_moves_before_the_zmp_does_and_only_if_it_can_see_far_enough(self):
        reference = np.concatenate([np.zeros(600), np.full(600, 0.2)])
        com, zmp = preview.follow(reference, 0.8, DT, 1.6)
        self.assertGreater(com[599], 0.05)                                           # already on its way at the jump
        self.assertGreater(com[500], 0.002)                                          # and moving half a second before it
        self.assertLess(np.abs(zmp[:560] - reference[:560]).max(), 0.01)
        self.assertLess(np.abs(zmp[640:] - reference[640:]).max(), 0.01)
        short, short_zmp = preview.follow(reference, 0.8, DT, 0.2)
        self.assertEqual(short[500], 0.0)                                            # it cannot see the jump yet
        self.assertGreater(np.abs(short_zmp[640:] - reference[640:]).max(), 0.05)

    def test_it_plans_the_same_walk_as_the_capture_point(self):
        phases = plan.walk(ROBOT)
        reference = plan.zmp_reference(phases, DT)
        by_capture = plan.com_reference(phases, W, DT)
        for axis in (0, 1):
            com, _ = preview.follow(reference[:, axis], ROBOT.height, DT, 1.6)
            self.assertLess(np.abs(com - by_capture[:, axis]).max(), 0.005)

    def test_a_wrong_height_moves_the_zmp_in_proportion(self):
        reference = plan.zmp_reference(plan.walk(ROBOT), DT)[:, 1]
        right = preview.follow(reference, 0.8, DT, 1.6)[1]
        ten = np.abs(preview.follow(reference, 0.88, DT, 1.6, model_height=0.8)[1] - right).max()
        twenty = np.abs(preview.follow(reference, 0.96, DT, 1.6, model_height=0.8)[1] - right).max()
        self.assertGreater(ten, 0.0)
        self.assertAlmostEqual(twenty / ten, 2.0, places=6)


class Balance(unittest.TestCase):
    def test_an_undisturbed_walk_follows_its_plan_and_never_needs_the_edge_of_the_foot(self):
        phases = plan.walk(ROBOT)
        run = balance.simulate(ROBOT, phases)
        self.assertFalse(run.fell)
        self.assertEqual(run.clipped, 0.0)
        planned = plan.com_reference(phases, W, DT)
        self.assertLess(np.abs(run.com[:len(planned)] - planned).max(), 1e-3)
        np.testing.assert_allclose(run.com[-1], phases[-1].zmp, atol=1e-3)
        self.assertEqual([side for _, _, side in run.feet], [phase.side for phase in phases] + [0])

    def test_standing_on_one_foot_the_limit_is_the_capture_point_reaching_the_edge(self):
        standing = plan.stand(ROBOT)
        for direction, half in (((1, 0), 0.11), ((-1, 0), 0.11), ((0, 1), 0.06), ((0, -1), 0.06)):
            limit = W * half
            self.assertFalse(balance.simulate(ROBOT, standing, (0.5, 0.97 * limit * np.array(direction)), stepping=False).fell)
            self.assertTrue(balance.simulate(ROBOT, standing, (0.5, 1.03 * limit * np.array(direction)), stepping=False).fell)

    def test_the_search_brackets_the_limit(self):
        standing = plan.stand(ROBOT)
        found = balance.largest_push(ROBOT, standing, 0.5, (1, 0), stepping=False, resolution=0.01)
        self.assertAlmostEqual(found, W * 0.11, delta=0.015)
        self.assertEqual(balance.largest_push(ROBOT, standing, 0.5, (1, 0), stepping=False, high=0.2), 0.2)   # never fell in the range asked

    def test_stepping_saves_a_walk_that_the_ankle_cannot(self):
        phases = plan.walk(ROBOT)
        when = phases[0].duration + 3 * ROBOT.step_time + 0.3 * ROBOT.step_time
        push = (when, np.array([0.5, 0.0]))
        without = balance.simulate(ROBOT, phases, push, stepping=False)
        with_steps = balance.simulate(ROBOT, phases, push, stepping=True)
        self.assertTrue(without.fell)
        self.assertFalse(with_steps.fell)
        nominal = balance.simulate(ROBOT, phases)
        moved = [b[1][0] - a[1][0] for a, b in zip(nominal.feet, with_steps.feet)]
        self.assertEqual(moved[:5], [0.0] * 5)                                       # nothing changes before the push
        self.assertGreater(moved[5], 0.05)                                           # the next foot lands further forward
        self.assertGreater(with_steps.clipped, 0.0)

    def test_a_push_towards_the_standing_foot_is_the_hard_one(self):
        phases = plan.walk(ROBOT)
        when = phases[0].duration + 3 * ROBOT.step_time + 0.3 * ROBOT.step_time      # standing on the right foot
        self.assertEqual(phases[4].side, -1)
        away = balance.largest_push(ROBOT, phases, when, (0, 1), resolution=0.02)
        towards = balance.largest_push(ROBOT, phases, when, (0, -1), resolution=0.02)
        self.assertGreater(away, towards + 0.04)

    def test_a_foot_goes_only_where_the_leg_can_put_it(self):
        standing = np.array([1.0, -0.1])                                             # the right foot; the left one swings
        np.testing.assert_allclose(balance.reachable(ROBOT, standing, -1, [1.2, 0.1]), [1.2, 0.1])
        np.testing.assert_allclose(balance.reachable(ROBOT, standing, -1, [2.0, 0.1]), [1.45, 0.1])
        np.testing.assert_allclose(balance.reachable(ROBOT, standing, -1, [0.0, 0.1]), [0.55, 0.1])
        np.testing.assert_allclose(balance.reachable(ROBOT, standing, -1, [1.2, -0.3]), [1.2, 0.02])     # no crossing over
        np.testing.assert_allclose(balance.reachable(ROBOT, standing, -1, [1.2, 0.9]), [1.2, 0.3])       # no splits
        np.testing.assert_allclose(balance.reachable(ROBOT, np.array([1.0, 0.1]), 1, [1.2, 0.3]), [1.2, -0.02])

    def test_a_foot_about_to_land_is_not_re_aimed(self):
        phases = plan.walk(ROBOT)
        begin = phases[0].duration + 3 * ROBOT.step_time
        nominal = balance.simulate(ROBOT, phases)
        late = balance.simulate(ROBOT, phases, (begin + 0.55, np.array([0.3, 0.0])))  # 0.05 s before touchdown
        early = balance.simulate(ROBOT, phases, (begin + 0.2, np.array([0.3, 0.0])))
        self.assertAlmostEqual(late.feet[5][1][0], nominal.feet[5][1][0])            # the foot in the air lands as planned
        self.assertGreater(late.feet[6][1][0], nominal.feet[6][1][0] + 0.02)         # the one after takes up the push
        self.assertGreater(early.feet[5][1][0], nominal.feet[5][1][0] + 0.02)

    def test_a_slow_ankle_survives_less(self):
        standing = plan.stand(ROBOT)
        quick = balance.largest_push(ROBOT, standing, 0.5, (1, 0), stepping=False, resolution=0.01)
        slow = balance.largest_push(ROBOT, standing, 0.5, (1, 0), stepping=False, resolution=0.01, lag=0.1)
        self.assertLess(slow, quick - 0.05)

    def test_prediction_matches_what_then_happens(self):
        phase = plan.stand(ROBOT, duration=0.6)[0]
        x = phase.zmp + np.array([0.15, 0.02])                                       # beyond the toe: the ZMP will be held at the edge
        landing = balance.predict(x, phase, phase.zmp, 0.4, W, 1.0 + 3.0 / W, DT)
        edge = phase.zmp[0] + 0.11
        self.assertAlmostEqual(landing[0], edge + (x[0] - edge) * np.exp(W * 0.4), places=9)
        self.assertLess(abs(landing[1] - phase.zmp[1]), 0.02)                        # the small sideways error is pulled in


class Study(unittest.TestCase):
    def test_the_example_holds_three_walks(self):
        out = run_study.example(ROBOT)
        self.assertEqual({"when", "push", "no push", "ankle", "stepping"}, set(out))
        self.assertFalse(out["no push"]["fell"])
        self.assertTrue(out["ankle"]["fell"])
        self.assertFalse(out["stepping"]["fell"])
        self.assertEqual(len(out["stepping"]["time"]), len(out["stepping"]["com"]))


if __name__ == "__main__":
    unittest.main()
