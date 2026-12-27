"""Demo: pick-and-place planning, teleop tracking, twin sync."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from arm.kinematics import PlanarArm
from arm.pick_place import PickPlaceTask
from arm.sim_to_real import DigitalTwin, SimToRealTransfer, domain_randomisation
from arm.teleop import TeleopController


def main():
    arm = PlanarArm()
    task = PickPlaceTask(arm)
    traj = task.plan(pick_xy=(0.45, 0.05), place_xy=(-0.40, 0.10))
    print(f"pick-and-place: {len(task.waypoints)} waypoints, "
          f"duration {traj.total:.2f} s")
    for t, q in traj.sample_all(dt=traj.total / 4):
        x, y, phi = arm.fk(q)
        print(f"  t={t:4.2f}s joints={[round(v, 3) for v in q]} "
              f"ee=({x:.3f}, {y:.3f})")
    print("phases:", " -> ".join(p.value for p in task.run(object_width=0.04)))

    teleop = TeleopController(arm)
    teleop.reset((0.0, 0.0, 0.0))
    for i in range(1, 21):
        leader = (0.02 * i, -0.015 * i, 0.01 * i)
        teleop.step(leader, t=i * 0.05)
    print(f"teleop: recorded {len(teleop.recording)} poses, "
          f"tracking error {teleop.tracking_error(leader):.4f} rad")

    twin = DigitalTwin(arm)
    transfer = SimToRealTransfer(calibration_offset=(0.01, -0.02, 0.005))
    cmd = twin.command(transfer.to_real(task.waypoints[2]))
    twin.observe(tuple(q + 0.004 for q in cmd), t=1.0)
    print(f"twin: divergence {twin.divergence():.4f} rad, "
          f"in_sync={twin.in_sync()}, latency budget {transfer.latency_s}s")
    print("domain randomisation sample:",
          {k: round(v, 3) for k, v in domain_randomisation(seed=7).items()})


if __name__ == "__main__":
    main()
