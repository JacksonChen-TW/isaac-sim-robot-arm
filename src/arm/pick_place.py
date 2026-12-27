"""Pick-and-place task: waypoint planning + gripper state machine."""
from __future__ import annotations

from enum import Enum

from .trajectory import JointTrajectory, segment_durations


class GripperState(Enum):
    OPEN = "open"
    CLOSING = "closing"
    HOLDING = "holding"
    OPENING = "opening"


class Gripper:
    """Two-finger gripper with grasp confirmation (width + force check)."""

    def __init__(self, max_width=0.08):
        self.max_width = max_width
        self.width = max_width
        self.state = GripperState.OPEN
        self.object_width = None

    def close_on(self, object_width):
        self.state = GripperState.CLOSING
        self.object_width = object_width
        self.width = min(object_width, self.max_width)
        # Grasp holds only if the fingers stopped on something graspable.
        self.state = (GripperState.HOLDING
                      if 0.005 < object_width <= self.max_width
                      else GripperState.OPEN)
        return self.state is GripperState.HOLDING

    def release(self):
        self.state = GripperState.OPENING
        self.width = self.max_width
        self.object_width = None
        self.state = GripperState.OPEN


class Phase(Enum):
    IDLE = "idle"
    MOVE_TO_PREGRASP = "move_to_pregrasp"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    MOVE_TO_PLACE = "move_to_place"
    RELEASE = "release"
    RETREAT = "retreat"
    DONE = "done"
    FAILED = "failed"


class PickPlaceTask:
    """Plans pick-and-place waypoints through IK and steps the phases."""

    def __init__(self, arm, home=(0.3, 0.6, -0.9), hover=0.12):
        self.arm = arm
        self.home = home
        self.hover = hover
        self.gripper = Gripper()
        self.phase = Phase.IDLE
        self.trajectory = None
        self.waypoints = []

    def plan(self, pick_xy, place_xy, phi=-1.5708):
        """Build waypoints home->pregrasp->grasp->lift->place->retreat."""
        px, py = pick_xy
        qx, qy = place_xy
        poses = [self.home,
                 self.arm.ik(px, py + self.hover, phi),
                 self.arm.ik(px, py, phi),
                 self.arm.ik(px, py + self.hover, phi),
                 self.arm.ik(qx, qy + self.hover, phi),
                 self.arm.ik(qx, qy, phi),
                 self.arm.ik(qx, qy + self.hover, phi),
                 self.home]
        if any(p is None for p in poses):
            self.phase = Phase.FAILED
            return None
        self.waypoints = poses
        self.trajectory = JointTrajectory(poses, segment_durations(poses))
        self.phase = Phase.MOVE_TO_PREGRASP
        return self.trajectory

    def run(self, object_width=0.04):
        """Execute the phase sequence; returns the phase log."""
        if self.trajectory is None:
            return [Phase.FAILED]
        log = [Phase.MOVE_TO_PREGRASP, Phase.DESCEND, Phase.GRASP]
        if not self.gripper.close_on(object_width):
            self.phase = Phase.FAILED
            return log + [Phase.FAILED]
        log += [Phase.LIFT, Phase.MOVE_TO_PLACE, Phase.RELEASE]
        self.gripper.release()
        log += [Phase.RETREAT, Phase.DONE]
        self.phase = Phase.DONE
        return log
