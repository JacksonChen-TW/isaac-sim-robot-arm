"""Planar 3-link arm kinematics (shoulder, elbow, wrist).

The Isaac Sim scene uses a 6-DoF arm; the planar chain here is the
working model for reach checks, IK seeding and trajectory validation
before commands are sent to the simulator / real arm.
"""
from __future__ import annotations

import math


class PlanarArm:
    def __init__(self, links=(0.40, 0.35, 0.15),
                 limits=((-3.0, 3.0), (-2.4, 2.4), (-2.8, 2.8))):
        self.links = tuple(links)
        self.limits = tuple(limits)

    @property
    def reach(self):
        return sum(self.links)

    def clamp(self, joints):
        return tuple(max(lo, min(hi, q))
                     for q, (lo, hi) in zip(joints, self.limits))

    def within_limits(self, joints):
        return all(lo - 1e-9 <= q <= hi + 1e-9
                   for q, (lo, hi) in zip(joints, self.limits))

    def fk(self, joints):
        """Forward kinematics -> (x, y, phi) end-effector pose."""
        x = y = angle = 0.0
        for q, length in zip(joints, self.links):
            angle += q
            x += length * math.cos(angle)
            y += length * math.sin(angle)
        return x, y, (angle + math.pi) % (2 * math.pi) - math.pi

    def joint_positions(self, joints):
        """[(x, y), ...] for base and every joint, for visualisation."""
        pts = [(0.0, 0.0)]
        x = y = angle = 0.0
        for q, length in zip(joints, self.links):
            angle += q
            x += length * math.cos(angle)
            y += length * math.sin(angle)
            pts.append((x, y))
        return pts

    def ik(self, x, y, phi=0.0, elbow_up=True):
        """Analytic IK for a target pose. Returns joints or None."""
        l1, l2, l3 = self.links
        wx = x - l3 * math.cos(phi)
        wy = y - l3 * math.sin(phi)
        d2 = wx * wx + wy * wy
        cos_elbow = (d2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        if cos_elbow < -1.0 or cos_elbow > 1.0:
            return None  # wrist target out of reach
        base = math.acos(cos_elbow)
        # Try the preferred elbow configuration first, then the other;
        # either is valid if it respects the joint limits.
        for elbow in ((base, -base) if elbow_up else (-base, base)):
            shoulder = math.atan2(wy, wx) - math.atan2(
                l2 * math.sin(elbow), l1 + l2 * math.cos(elbow))
            wrist = phi - shoulder - elbow
            wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
            joints = (wrap(shoulder), elbow, wrap(wrist))
            if self.within_limits(joints):
                return joints
        return None
