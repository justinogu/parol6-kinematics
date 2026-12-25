"""Geometric Jacobian, manipulability and singularity measures for PAROL6."""
import numpy as np
from .model import fkine_all, A2, A3, D4
from .ik import PHI


def jacob0(q, tool=True):
    """6x6 geometric Jacobian in the base frame, [v; w] = J qdot.

    Modified DH: joint i rotates about z_i of frame i, with origin o_i.
    """
    Ts = fkine_all(q, tool)
    pe = Ts[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z = Ts[i + 1][:3, 2]
        o = Ts[i + 1][:3, 3]
        J[:3, i] = np.cross(z, pe - o)
        J[3:, i] = z
    return J


def jacob_numeric(q, tool=True, eps=1e-6):
    """Finite-difference check of the translational Jacobian rows."""
    J = np.zeros((3, 6))
    for i in range(6):
        dq = np.zeros(6); dq[i] = eps
        J[:, i] = (fkine_all(q + dq, tool)[-1][:3, 3]
                   - fkine_all(q - dq, tool)[-1][:3, 3]) / (2 * eps)
    return J


def manipulability(q, tool=True, translational=False):
    """Yoshikawa manipulability w = sqrt(det(J J^T))."""
    J = jacob0(q, tool)
    if translational:
        J = J[:3]
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def det_factors(q):
    """Analytical factorisation of the Jacobian determinant
    (derived and verified in symbolic_derivation.py):

        det J = A2 * r_w * (D4 cos q3 - A3 sin q3) * sin q5

    r_w   : radial distance of the wrist centre from the J1 axis (shoulder)
    elbow : D4 cos q3 - A3 sin q3 = L3 sin(phi - q3)                 (elbow)
    wrist : sin q5                                                   (wrist)
    """
    from .model import wrist_centre
    pw = wrist_centre(q)
    r_w = np.hypot(pw[0], pw[1])
    elbow = D4 * np.cos(q[2]) - A3 * np.sin(q[2])
    wrist = np.sin(q[4])
    return r_w, elbow, wrist


def det_analytic(q):
    """Signed analytic det J (r_w signed so it matches the numeric value)."""
    from .model import A1
    b = q[1] - q[2]
    r_w = A1 + A2 * np.cos(q[1]) + A3 * np.cos(b) - D4 * np.sin(b)
    return A2 * r_w * (D4 * np.cos(q[2]) - A3 * np.sin(q[2])) * np.sin(q[4])


Q3_ELBOW_SING = np.arctan2(D4, A3) % (2 * np.pi)   # tan q3 = D4/A3
