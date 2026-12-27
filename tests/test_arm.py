import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arm.kinematics import PlanarArm
from arm.pick_place import Gripper, GripperState, Phase, PickPlaceTask
from arm.sim_to_real import (DigitalTwin, SimToRealTransfer,
                             domain_randomisation)
from arm.teleop import TeleopController
from arm.trajectory import (JointTrajectory, quintic, segment_durations,
                            trapezoidal_duration)


class TestKinematics(unittest.TestCase):
    def setUp(self):
        self.arm = PlanarArm()

    def test_fk_straight(self):
        x, y, phi = self.arm.fk((0, 0, 0))
        self.assertAlmostEqual(x, self.arm.reach)
        self.assertAlmostEqual(y, 0.0)
        self.assertAlmostEqual(phi, 0.0)

    def test_ik_fk_roundtrip(self):
        for target in [(0.45, 0.05), (-0.40, 0.10), (0.3, 0.35), (0.55, -0.1)]:
            q = self.arm.ik(*target, phi=-math.pi / 2)
            self.assertIsNotNone(q, target)
            x, y, phi = self.arm.fk(q)
            self.assertAlmostEqual(x, target[0], places=6)
            self.assertAlmostEqual(y, target[1], places=6)
            self.assertAlmostEqual(phi, -math.pi / 2, places=6)

    def test_ik_out_of_reach(self):
        self.assertIsNone(self.arm.ik(2.0, 0.0))

    def test_clamp_and_limits(self):
        q = self.arm.clamp((9, -9, 0))
        self.assertTrue(self.arm.within_limits(q))
        self.assertEqual(len(self.arm.joint_positions(q)), 4)


class TestTrajectory(unittest.TestCase):
    def test_quintic_endpoints(self):
        self.assertEqual(quintic(0.2, 1.0, 2.0, 0.0), (0.2, 0.0, 0.0))
        pos, vel, acc = quintic(0.2, 1.0, 2.0, 2.0)
        self.assertAlmostEqual(pos, 1.0)
        self.assertAlmostEqual(vel, 0.0)
        self.assertAlmostEqual(acc, 0.0)
        mid, _, _ = quintic(0.0, 1.0, 2.0, 1.0)
        self.assertAlmostEqual(mid, 0.5)

    def test_joint_trajectory(self):
        wps = [(0, 0, 0), (0.5, -0.5, 0.3), (0, 0, 0)]
        traj = JointTrajectory(wps, segment_durations(wps))
        self.assertEqual(traj.sample(0), (0, 0, 0))
        self.assertEqual(traj.sample(traj.total), (0, 0, 0))
        samples = traj.sample_all(dt=0.1)
        self.assertGreater(len(samples), 5)

    def test_trapezoidal(self):
        self.assertEqual(trapezoidal_duration(0, 1.2, 2.5), 0.0)
        short = trapezoidal_duration(0.1, 1.2, 2.5)
        long = trapezoidal_duration(2.0, 1.2, 2.5)
        self.assertLess(short, long)


class TestPickPlace(unittest.TestCase):
    def test_full_cycle(self):
        task = PickPlaceTask(PlanarArm())
        traj = task.plan((0.45, 0.05), (-0.40, 0.10))
        self.assertIsNotNone(traj)
        log = task.run(object_width=0.04)
        self.assertEqual(log[0], Phase.MOVE_TO_PREGRASP)
        self.assertEqual(log[-1], Phase.DONE)
        self.assertIs(task.gripper.state, GripperState.OPEN)

    def test_unreachable_pick_fails(self):
        task = PickPlaceTask(PlanarArm())
        self.assertIsNone(task.plan((2.0, 0.0), (0.4, 0.1)))
        self.assertIs(task.phase, Phase.FAILED)

    def test_gripper_grasp_check(self):
        g = Gripper()
        self.assertTrue(g.close_on(0.04))
        self.assertIs(g.state, GripperState.HOLDING)
        g.release()
        self.assertFalse(g.close_on(0.20))   # wider than the gripper
        self.assertFalse(g.close_on(0.0))    # nothing there


class TestTeleopAndTwin(unittest.TestCase):
    def test_teleop_converges_and_records(self):
        teleop = TeleopController(PlanarArm())
        teleop.reset((0, 0, 0))
        leader = (0.4, -0.3, 0.2)
        for i in range(60):
            teleop.step(leader, t=i * 0.05)
        self.assertLess(teleop.tracking_error(leader), 0.01)
        self.assertEqual(len(teleop.recording), 61)

    def test_teleop_rate_limit(self):
        teleop = TeleopController(PlanarArm(), max_step=0.05)
        teleop.reset((0, 0, 0))
        q = teleop.step((2.0, 0, 0), t=0.05)
        self.assertLessEqual(abs(q[0]), 0.05 + 1e-9)

    def test_twin_sync_and_transfer(self):
        arm = PlanarArm()
        twin = DigitalTwin(arm)
        cmd = twin.command((0.3, 0.6, -0.9))
        twin.observe(tuple(q + 0.005 for q in cmd))
        self.assertTrue(twin.in_sync())
        twin.observe(tuple(q + 0.2 for q in cmd))
        self.assertFalse(twin.in_sync())

        transfer = SimToRealTransfer(calibration_offset=(0.01, -0.02, 0.0))
        sim = (0.3, 0.6, -0.9)
        back = transfer.to_sim(transfer.to_real(sim))
        for a, b in zip(sim, back):
            self.assertAlmostEqual(a, b)

    def test_domain_randomisation_ranges(self):
        cfg = domain_randomisation(seed=3)
        self.assertTrue(0.4 <= cfg["friction"] <= 1.2)
        self.assertTrue(0.05 <= cfg["object_mass_kg"] <= 0.5)
        self.assertEqual(cfg, domain_randomisation(seed=3))  # deterministic


if __name__ == "__main__":
    unittest.main()
