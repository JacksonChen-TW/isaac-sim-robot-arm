"""Digital-twin state sync and sim-to-real transfer helpers.

The twin mirrors the real arm's joint state inside Isaac Sim; commands
validated in simulation are transferred with a calibration offset, a
latency budget, and domain-randomisation ranges used during training so
the policy survives contact / friction / mass variation on hardware.
"""
from __future__ import annotations

import random


class DigitalTwin:
    """Mirrors commanded vs measured joint state and reports divergence."""

    def __init__(self, arm):
        self.arm = arm
        self.commanded = None
        self.measured = None
        self.history = []

    def command(self, joints):
        self.commanded = self.arm.clamp(tuple(joints))
        return self.commanded

    def observe(self, measured_joints, t=0.0):
        self.measured = tuple(measured_joints)
        err = self.divergence()
        self.history.append((t, err))
        return err

    def divergence(self):
        if self.commanded is None or self.measured is None:
            return 0.0
        return max(abs(c - m) for c, m in zip(self.commanded, self.measured))

    def in_sync(self, tol=0.02):
        return self.divergence() <= tol


class SimToRealTransfer:
    def __init__(self, calibration_offset=(0.0, 0.0, 0.0), latency_s=0.03):
        self.offset = tuple(calibration_offset)
        self.latency_s = latency_s

    def to_real(self, sim_joints):
        """Apply the measured sim->real joint offset before commanding."""
        return tuple(q + o for q, o in zip(sim_joints, self.offset))

    def to_sim(self, real_joints):
        return tuple(q - o for q, o in zip(real_joints, self.offset))


def domain_randomisation(seed=0, ranges=None):
    """Sample one randomised physics configuration for robust training."""
    ranges = ranges or {
        "friction": (0.4, 1.2),
        "object_mass_kg": (0.05, 0.5),
        "joint_damping": (0.05, 0.3),
        "camera_noise_px": (0.0, 2.0),
        "light_intensity": (0.7, 1.3),
    }
    rng = random.Random(seed)
    return {k: rng.uniform(lo, hi) for k, (lo, hi) in ranges.items()}
