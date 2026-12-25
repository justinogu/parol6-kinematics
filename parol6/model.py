"""
PAROL6 kinematic model -- modified (Craig) Denavit-Hartenberg convention.

MECH522 Principles of Robotics, METU NCC, 2026-2027 Fall project.

Link dimensions are taken from the PAROL6 documentation (Source Robotics,
standard pneumatic gripper).  All lengths are in millimetres, angles in radians.

Modified DH link transform (Craig):
    T_{i-1,i} = Rx(alpha_{i-1}) * Tx(a_{i-1}) * Rz(theta_i) * Tz(d_i)
"""
import numpy as np

# ---------------------------------------------------------------- dimensions
D1 = 110.50     # base plate -> shoulder height
A1 = 23.42      # shoulder axis offset from J1 axis
A2 = 180.00     # upper arm length
A3 = -43.50     # elbow offset (perpendicular to forearm)
D4 = -176.35    # forearm length (elbow -> wrist centre)
D6 = -62.80     # wrist centre -> flange
A7 = -45.25     # flange -> gripper TCP lateral offset (pneumatic gripper)

# Modified DH table: (alpha_{i-1}, a_{i-1}, d_i, theta offset)
MDH = np.array([
    [0.0,        0.0, D1, 0.0],
    [-np.pi / 2, A1,  0.0, 0.0],
    [np.pi,      A2,  0.0, 0.0],
    [np.pi / 2,  A3,  D4, 0.0],
    [-np.pi / 2, 0.0, 0.0, 0.0],
    [np.pi / 2,  0.0, D6, 0.0],
])

# Joint limits [rad] (PAROL6 docs; J2 limits re-ordered min < max)
QLIM = np.deg2rad(np.array([
    [-123.047, 123.047],
    [-145.009, -3.375],
    [107.866, 287.868],
    [-105.470, 105.470],
    [-90.000, 90.000],
    [0.000, 360.000],
]))

Q_STANDBY = np.deg2rad([0, -90, 180, 0, 0, 180])

# Recommended home pose. The manufacturer's standby pose has q5 = 0, which is
# the wrist singularity (det J = 0). Tilting only q5 to 45 deg keeps the
# shoulder (r_w ~ 200 mm) and elbow (97 % of its maximum) terms unchanged,
# raises sin q5 to 0.71 and leaves q5 in the middle of its +/-90 deg range.
Q_HOME = np.deg2rad([0, -90, 180, 0, 45, 180])


def _rotx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def _transx(a):
    T = np.eye(4); T[0, 3] = a; return T


# Tool transform flange(6) -> TCP: Tx(A7) * Rx(pi)
T_TOOL = _transx(A7) @ _rotx(np.pi)


def mdh_transform(alpha, a, d, theta):
    """Single modified-DH homogeneous transform T_{i-1,i}."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct,      -st,      0.0,  a],
        [st * ca, ct * ca, -sa,  -sa * d],
        [st * sa, ct * sa,  ca,   ca * d],
        [0.0,     0.0,      0.0,  1.0],
    ])


def link_transforms(q):
    """List of the six individual transforms T_{i-1,i}(q_i)."""
    return [mdh_transform(al, a, d, q[i] + off)
            for i, (al, a, d, off) in enumerate(MDH)]


def fkine_all(q, tool=True):
    """Cumulative transforms [T_00, T_01, ..., T_06, (T_0T)]."""
    Ts = [np.eye(4)]
    for A in link_transforms(q):
        Ts.append(Ts[-1] @ A)
    if tool:
        Ts.append(Ts[-1] @ T_TOOL)
    return Ts


def fkine(q, tool=True):
    """End-effector pose T_0T (tool=True) or flange pose T_06."""
    return fkine_all(q, tool)[-1]


def wrist_centre(q):
    """Closed-form wrist-centre position (origin of frames 4 and 5)."""
    q1, q2, q3 = q[0], q[1], q[2]
    b = q2 - q3
    r = A1 + A2 * np.cos(q2) + A3 * np.cos(b) - D4 * np.sin(b)
    z = D1 - A2 * np.sin(q2) - A3 * np.sin(b) - D4 * np.cos(b)
    return np.array([r * np.cos(q1), r * np.sin(q1), z])


def within_limits(q, tol=1e-9):
    q = np.asarray(q)
    return bool(np.all(q >= QLIM[:, 0] - tol) and np.all(q <= QLIM[:, 1] + tol))
