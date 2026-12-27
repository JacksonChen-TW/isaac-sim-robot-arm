# Isaac Sim Robot Arm — Digital Twin & Sim-to-Real

Robot-arm work built around NVIDIA Isaac Sim: a digital twin of the arm
for trajectory validation, teleoperation with trajectory recording, and
pick-and-place task planning that transfers from simulation to hardware.

## What is here

- **Kinematics** (`kinematics.py`) — planar 3-link working model of the
  arm: forward kinematics, analytic IK with elbow configuration, joint
  limits and reach checks. Used to seed and validate poses before they
  are sent to the Isaac Sim scene or the real arm.
- **Trajectory generation** (`trajectory.py`) — quintic-polynomial joint
  blends (zero velocity/acceleration at waypoints) and trapezoidal
  velocity-profile timing from per-joint velocity/acceleration limits.
- **Pick-and-place** (`pick_place.py`) — waypoint planning
  (home → pre-grasp → descend → grasp → lift → place → retreat) through
  IK, plus a gripper state machine with grasp confirmation by object
  width.
- **Teleoperation** (`teleop.py`) — leader-to-follower joint mapping with
  low-pass smoothing, per-tick rate limiting, motion scaling and joint
  clamping; every commanded pose is recorded as a trajectory for replay
  and imitation learning.
- **Digital twin & sim-to-real** (`sim_to_real.py`) — commanded vs
  measured joint-state mirroring with divergence monitoring, measured
  sim→real calibration offsets, latency budget, and domain-randomisation
  sampling (friction, mass, damping, camera noise, lighting) for robust
  policy training.

## Run

```bash
python3 main.py                                  # pick-and-place + teleop demo
python3 -m unittest discover -s tests -v         # tests
```

Pure Python standard library; no installation needed. The Isaac Sim
scene, USD assets and hardware drivers live outside this repo — this is
the planning / control logic that sits in front of them.

## Layout

```
src/arm/kinematics.py    FK / IK, joint limits, reach
src/arm/trajectory.py    quintic blends, trapezoidal timing
src/arm/pick_place.py    task phases, gripper state machine
src/arm/teleop.py        leader-follower mapping, recording
src/arm/sim_to_real.py   digital twin, calibration, domain randomisation
tests/test_arm.py
main.py                  demo
```

## Figures

![Arm kinematics](images/arm-kinematics.svg)

![Pick-and-place trajectory](images/pick-place-trajectory.svg)

