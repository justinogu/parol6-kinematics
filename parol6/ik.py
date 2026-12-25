"""
Closed-form inverse kinematics for PAROL6 using spherical-wrist decoupling.

Position problem  (q1, q2, q3) : wrist centre p_w
Orientation problem (q4, q5, q6): R_36 = R_03^T R_06
Up to 8 solutions: shoulder (front/back) x elbow (up/down) x wrist (flip/no-flip).
"""
import itertools
import numpy as np
from .model import (A1, A2, A3, D1, D4, D6, T_TOOL, QLIM, fkine_all,
                    within_limits)

L3 = np.hypot(A3, D4)          # effective forearm length (elbow -> wrist centre)
PHI = np.arctan2(D4, A3)       # constant forearm offset angle


def _wrap_into(angle, lo, hi):
    """Shift angle by multiples of 2*pi so it lies in [lo, hi] if possible."""
    for k in (-2, -1, 0, 1, 2):
        a = angle + 2 * np.pi * k
        if lo - 1e-9 <= a <= hi + 1e-9:
            return a
    return np.mod(angle + np.pi, 2 * np.pi) - np.pi


def ik_all(T_target, tool=True):
    """Return all real IK solutions (list of 6-vectors) for a 4x4 target pose.

    Solutions are wrapped into the joint-limit intervals where possible;
    use filter_limits() to keep only feasible ones.
    """
    T06 = T_target @ np.linalg.inv(T_TOOL) if tool else T_target
    R06, p6 = T06[:3, :3], T06[:3, 3]
    # wrist centre: frame-6 origin = p_w + D6 * z6  ->  p_w = p6 - D6 * z6
    pw = p6 - D6 * R06[:, 2]
    x, y, z = pw

    sols = []
    for shoulder, elbow in itertools.product((+1, -1), (+1, -1)):
        q1 = np.arctan2(shoulder * y, shoulder * x)
        rho = shoulder * np.hypot(x, y) - A1
        h = D1 - z
        D = (rho**2 + h**2 - A2**2 - L3**2) / (2 * A2 * L3)
        if abs(D) > 1 + 1e-9:
            continue                                # out of reach
        D = np.clip(D, -1, 1)
        delta = elbow * np.arccos(D)                # gamma - q2
        q2 = np.arctan2(h, rho) - np.arctan2(L3 * np.sin(delta),
                                             A2 + L3 * np.cos(delta))
        gamma = q2 + delta
        beta = gamma - PHI                          # beta = q2 - q3
        q3 = q2 - beta

        # orientation sub-problem
        q123 = np.array([q1, q2, q3, 0, 0, 0])
        R03 = fkine_all(q123, tool=False)[3][:3, :3]
        R36 = R03.T @ R06
        c5 = -R36[1, 2]
        for wrist in (+1, -1):
            s5 = wrist * np.hypot(R36[0, 2], R36[2, 2])
            q5 = np.arctan2(s5, c5)
            if abs(s5) < 1e-9:                      # wrist singular: q4 := 0
                q4 = 0.0
                # R36[0,0] = cos(q4 +/- q6) ; choose q6 accordingly
                q6 = np.arctan2(-R36[0, 1], R36[0, 0]) * (1 if c5 > 0 else -1)
            else:
                q4 = np.arctan2(R36[2, 2] / s5, R36[0, 2] / s5)
                q6 = np.arctan2(-R36[1, 1] / s5, R36[1, 0] / s5)
            q = np.array([q1, q2, q3, q4, q5, q6])
            q = np.array([_wrap_into(q[i], *QLIM[i]) for i in range(6)])
            sols.append(q)
    return sols


def filter_limits(sols):
    return [q for q in sols if within_limits(q)]


def ik(T_target, q_ref=None, tool=True):
    """Feasible IK solution closest to q_ref (for continuous trajectories)."""
    sols = filter_limits(ik_all(T_target, tool))
    if not sols:
        return None
    if q_ref is None:
        return sols[0]
    return min(sols, key=lambda s: np.linalg.norm(s - q_ref))
