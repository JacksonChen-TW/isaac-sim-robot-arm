"""Teleoperation: leader-to-follower joint mapping with smoothing.

A leader arm (or SpaceMouse / gamepad stream) produces target joint
angles; the follower tracks them through a first-order low-pass filter
with rate limiting and joint-limit clamping, and every commanded pose is
recorded as a trajectory for later replay / imitation learning.
"""
from __future__ import annotations

import math


class TeleopController:
    def __init__(self, arm, alpha=0.35, max_step=0.08, scale=1.0):
        self.arm = arm
        self.alpha = alpha          # low-pass coefficient per tick
        self.max_step = max_step    # rad per tick rate limit
        self.scale = scale          # leader:follower motion scaling
        self.current = None
        self.recording = []

    def reset(self, joints):
        self.current = tuple(joints)
        self.recording = [(0.0, self.current)]

    def step(self, leader_joints, t):
        if self.current is None:
            self.reset(tuple(q * self.scale for q in leader_joints))
            return self.current
        nxt = []
        for cur, lead in zip(self.current, leader_joints):
            target = lead * self.scale
            smoothed = cur + self.alpha * (target - cur)
            delta = max(-self.max_step, min(self.max_step, smoothed - cur))
            nxt.append(cur + delta)
        self.current = self.arm.clamp(tuple(nxt))
        self.recording.append((t, self.current))
        return self.current

    def tracking_error(self, leader_joints):
        if self.current is None:
            return math.inf
        return math.sqrt(sum((c - l * self.scale) ** 2
                             for c, l in zip(self.current, leader_joints)))
