"""Joint-space trajectory generation: quintic blends and trapezoidal profiles."""
from __future__ import annotations

import math


def quintic(q0, q1, duration, t):
    """Quintic polynomial segment -> (position, velocity, acceleration).

    Zero velocity and acceleration at both ends, so segments can be
    chained for pick-and-place waypoints without jerks.
    """
    if duration <= 0:
        raise ValueError("duration must be positive")
    s = max(0.0, min(1.0, t / duration))
    h = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    hd = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / duration
    hdd = (60 * s - 180 * s ** 2 + 120 * s ** 3) / duration ** 2
    dq = q1 - q0
    return q0 + dq * h, dq * hd, dq * hdd


class JointTrajectory:
    """Multi-waypoint trajectory with quintic blends between waypoints."""

    def __init__(self, waypoints, durations):
        if len(durations) != len(waypoints) - 1:
            raise ValueError("need one duration per segment")
        self.waypoints = [tuple(w) for w in waypoints]
        self.durations = list(durations)
        self.total = sum(durations)

    def sample(self, t):
        """Joint positions at time t (clamped to the trajectory span)."""
        t = max(0.0, min(self.total, t))
        acc = 0.0
        for i, dur in enumerate(self.durations):
            if t <= acc + dur or i == len(self.durations) - 1:
                local = t - acc
                return tuple(quintic(a, b, dur, local)[0]
                             for a, b in zip(self.waypoints[i],
                                             self.waypoints[i + 1]))
            acc += dur
        return self.waypoints[-1]

    def sample_all(self, dt=0.05):
        n = int(self.total / dt)
        return [(i * dt, self.sample(i * dt)) for i in range(n + 1)]


def trapezoidal_duration(distance, vmax, amax):
    """Time for a trapezoidal (or triangular) velocity profile move."""
    if distance <= 0:
        return 0.0
    t_acc = vmax / amax
    d_acc = 0.5 * amax * t_acc ** 2
    if 2 * d_acc >= distance:  # triangular: never reaches vmax
        return 2 * math.sqrt(distance / amax)
    return 2 * t_acc + (distance - 2 * d_acc) / vmax


def segment_durations(waypoints, vmax=1.2, amax=2.5, min_duration=0.4):
    """Per-segment durations from the slowest joint of each segment."""
    durations = []
    for a, b in zip(waypoints, waypoints[1:]):
        slowest = max(trapezoidal_duration(abs(y - x), vmax, amax)
                      for x, y in zip(a, b))
        durations.append(max(min_duration, slowest))
    return durations
