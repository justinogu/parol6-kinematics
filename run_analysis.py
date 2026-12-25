"""
PAROL6 kinematic analysis -- verification and figure generation.

    python run_analysis.py

Produces figures/*.png and results/*.txt|json used in the report.
"""
import json
import os
import time
from math import pi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from parol6.model import (QLIM, Q_STANDBY, Q_HOME, fkine, fkine_all, wrist_centre,
                          within_limits, A2, A3, D4)
from parol6.ik import ik_all, ik, filter_limits
from parol6.jacobian import (jacob0, jacob_numeric, manipulability,
                             det_analytic, Q3_ELBOW_SING)

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
rng = np.random.default_rng(522)
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": 0.3})
C1, C2, C3, C4 = "#1f4e79", "#c0504d", "#4f9a59", "#e69f00"
res = {}


def rand_q(n):
    return rng.uniform(QLIM[:, 0], QLIM[:, 1], size=(n, 6))


def rot_err(R1, R2):
    """Angle of R1^T R2 [rad]."""
    # numerically robust: ||R1-R2||_F = 2*sqrt(2)*sin(theta/2)
    x = np.linalg.norm(R1 - R2) / (2 * np.sqrt(2))
    return float(2 * np.arcsin(min(x, 1.0)))


# ------------------------------------------------------------------ 1. FK check
def rtb_model():
    import roboticstoolbox as rtb
    a1, a2, a3, a4, a5, a6, a7 = 110.5, 23.42, 180, 43.5, 176.35, 62.8, 45.25
    return rtb.DHRobot([
        rtb.RevoluteDH(d=a1, a=a2, alpha=-pi / 2),
        rtb.RevoluteDH(a=a3, alpha=pi),
        rtb.RevoluteDH(alpha=pi / 2, a=-a4),
        rtb.RevoluteDH(d=-a5, alpha=-pi / 2),
        rtb.RevoluteDH(alpha=pi / 2),
        rtb.RevoluteDH(alpha=pi, a=-a7, d=-a6)], name="PAROL6_std")


Q = rand_q(2000)
try:
    rob = rtb_model()
    e_fk = [np.abs(fkine(q) - rob.fkine(q).A).max() for q in Q]
    e_J = [np.abs(jacob0(q) - rob.jacob0(q)).max() for q in Q[:500]]
    res["fk_vs_rtb_max_abs"] = float(np.max(e_fk))
    res["jac_vs_rtb_max_abs"] = float(np.max(e_J))
except ImportError:
    res["fk_vs_rtb_max_abs"] = None
e_Jn = [np.abs(jacob0(q)[:3] - jacob_numeric(q)).max() for q in Q[:500]]
e_det = [abs(np.linalg.det(jacob0(q)) - det_analytic(q)) /
         max(1, abs(det_analytic(q))) for q in Q[:500]]
res["jac_vs_numeric_max_abs"] = float(np.max(e_Jn))
res["det_analytic_rel_err"] = float(np.max(e_det))
res["T_standby"] = np.round(fkine(Q_STANDBY), 3).tolist()
res["T_home"] = np.round(fkine(Q_HOME), 3).tolist()

# ------------------------------------------------------------------ 2. IK check
pos_e, rot_e, nsol, nfeas, recovered = [], [], [], [], 0
t0 = time.perf_counter()
for q in Q:
    T = fkine(q)
    sols = ik_all(T)
    feas = filter_limits(sols)
    nsol.append(len(sols)); nfeas.append(len(feas))
    for s in sols:
        Ts = fkine(s)
        pos_e.append(np.linalg.norm(Ts[:3, 3] - T[:3, 3]))
        rot_e.append(rot_err(Ts[:3, :3], T[:3, :3]))
    if any(np.allclose(np.mod(s - q + pi, 2 * pi) - pi, 0, atol=1e-6) for s in sols):
        recovered += 1
dt = (time.perf_counter() - t0) / len(Q)
res.update(ik_max_pos_err_mm=float(np.max(pos_e)),
           ik_max_rot_err_rad=float(np.max(rot_e)),
           ik_mean_solutions=float(np.mean(nsol)),
           ik_mean_feasible=float(np.mean(nfeas)),
           ik_recovered_fraction=recovered / len(Q),
           ik_time_ms=dt * 1e3, n_tests=len(Q))

# ------------------------------------------------------------- 3. workspace
N = 150_000
Qw = rand_q(N)
P = np.array([fkine(q)[:3, 3] for q in Qw])
PW = np.array([wrist_centre(q) for q in Qw])
r = np.hypot(P[:, 0], P[:, 1])
res.update(ws_max_reach_tcp_mm=float(np.linalg.norm(P - [0, 0, 110.5], axis=1).max()),
           ws_max_radial_mm=float(r.max()),
           ws_z_min_mm=float(P[:, 2].min()), ws_z_max_mm=float(P[:, 2].max()),
           wc_max_radial_mm=float(np.hypot(PW[:, 0], PW[:, 1]).max()))
vox = 10.0
res["ws_volume_m3_voxel10mm"] = len(np.unique(np.floor(P / vox), axis=0)) * (vox / 1000) ** 3

fig = plt.figure(figsize=(13.5, 4.4))
ax = fig.add_subplot(131, projection="3d")
idx = rng.choice(N, 12000, replace=False)
ax.scatter(*P[idx].T, s=0.3, c=P[idx, 2], cmap="viridis", alpha=0.5)
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
ax.set_title("(a) TCP reachable set (3-D)")
ax.set_box_aspect((1, 1, 0.8))
ax2 = fig.add_subplot(132)
ax2.scatter(P[:, 0], P[:, 2], s=0.1, c=C1, alpha=0.15, label="TCP")
ax2.scatter(PW[::5, 0], PW[::5, 2], s=0.1, c=C2, alpha=0.15, label="wrist centre")
ax2.set_xlabel("x [mm]"); ax2.set_ylabel("z [mm]"); ax2.set_aspect("equal")
ax2.set_title("(b) Side view (x-z projection)")
ax2.legend(markerscale=30, loc="lower left", fontsize=8)
ax3 = fig.add_subplot(133)
ax3.scatter(P[:, 0], P[:, 1], s=0.1, c=C1, alpha=0.15)
ax3.set_xlabel("x [mm]"); ax3.set_ylabel("y [mm]"); ax3.set_aspect("equal")
ax3.set_title(r"(c) Top view (x-y), $q_1\in[\pm123^\circ]$")
fig.subplots_adjust(wspace=0.35); fig.savefig("figures/workspace.png"); plt.close(fig)


# ------------------------------------------------------------- 4. robot plot
def draw_robot(ax, q, color=C1, label=None, lw=2.5):
    Ts = fkine_all(q, tool=True)
    pts = np.array([T[:3, 3] for T in Ts])
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color=color, lw=lw, ms=3,
            label=label)
    Tt = Ts[-1]
    for k, c in zip(range(3), ("r", "g", "b")):
        e = Tt[:3, 3] + 40 * Tt[:3, k]
        ax.plot(*zip(Tt[:3, 3], e), color=c, lw=1.2)


fig = plt.figure(figsize=(5.5, 4.5))
ax = fig.add_subplot(111, projection="3d")
draw_robot(ax, Q_STANDBY, C1, "standby  q=(0,-90,180,0,0,180)°")
draw_robot(ax, Q_HOME, C3, "home  q=(0,-90,180,0,45,180)°")
draw_robot(ax, np.deg2rad([35, -60, 200, 40, 50, 150]), C2,
           "q=(35,-60,200,40,50,150)°")
ax.set_xlim(-100, 350); ax.set_ylim(-225, 225); ax.set_zlim(0, 400)
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
ax.legend(fontsize=7, loc="upper left"); ax.set_box_aspect((1, 1, 0.9))
ax.set_title("PAROL6 skeleton from modified-DH FK")
fig.savefig("figures/robot_poses.png"); plt.close(fig)

# ------------------------------------------------------------- 5. trajectories
R_down = np.diag([1.0, -1.0, -1.0])      # tool z pointing down (-z0)


def pose(p, R=R_down):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p; return T


def track(points, name, title):
    q_prev = None
    qs, err = [], []
    for p in points:
        T = pose(p)
        q = ik(T, q_prev)
        if q is None:
            raise RuntimeError(f"{name}: point {p} not reachable")
        qs.append(q); q_prev = q
        Tq = fkine(q)
        err.append((np.linalg.norm(Tq[:3, 3] - p), rot_err(Tq[:3, :3], R_down)))
    qs, err = np.array(qs), np.array(err)
    act = np.array([fkine(q)[:3, 3] for q in qs])
    w = np.array([manipulability(q) for q in qs])
    s = np.linspace(0, 1, len(points))
    fig = plt.figure(figsize=(12, 3.6))
    ax = fig.add_subplot(141, projection="3d")
    ax.plot(*points.T, "k--", lw=1, label="desired")
    ax.plot(*act.T, color=C2, lw=2, alpha=0.7, label="FK(IK(x))")
    for k in (0, len(qs) // 2, len(qs) - 1):
        draw_robot(ax, qs[k], color="0.55", lw=1.2)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.legend(fontsize=7); ax.set_title(f"(a) {title}")
    ax = fig.add_subplot(142)
    for i in range(6):
        ax.plot(s, np.rad2deg(qs[:, i]), label=f"$q_{i+1}$")
    ax.set_xlabel("path parameter s"); ax.set_ylabel("joint angle [deg]")
    ax.legend(fontsize=7, ncol=2); ax.set_title("(b) Joint trajectories")
    ax = fig.add_subplot(143)
    ax.semilogy(s, err[:, 0] + 1e-16, color=C1, label="position [mm]")
    ax.semilogy(s, err[:, 1] + 1e-16, color=C3, label="orientation [rad]")
    ax.set_xlabel("s"); ax.set_ylabel("error"); ax.legend(fontsize=7)
    ax.set_title("(c) Tracking error")
    ax = fig.add_subplot(144)
    ax.plot(s, w / 1e6, color=C4)
    ax.set_xlabel("s"); ax.set_ylabel(r"$w=\sqrt{\det JJ^T}$ [$10^6$]")
    ax.set_title("(d) Manipulability along path")
    fig.tight_layout(); fig.savefig(f"figures/traj_{name}.png"); plt.close(fig)
    lim_ok = all(within_limits(q) for q in qs)
    return dict(max_pos_err_mm=float(err[:, 0].max()),
                max_rot_err_rad=float(err[:, 1].max()),
                max_joint_step_deg=float(np.rad2deg(np.abs(np.diff(qs, axis=0)).max())),
                within_limits=lim_ok, w_min=float(w.min()), n=len(points))


n = 200
line = np.linspace([180, -120, 120], [260, 120, 60], n)
th = np.linspace(0, 2 * pi, n)
circle = np.c_[230 + 60 * np.cos(th), 60 * np.sin(th), np.full(n, 100.0)]
res["traj_line"] = track(line, "line", "Straight line")
res["traj_circle"] = track(circle, "circle", "Circle r=60 mm")

# ------------------------------------------------------------- 6. singularities
# (a) det(J) factors over q3 and q5; (b) manipulability map in x-z plane
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
q3 = np.linspace(QLIM[2, 0], QLIM[2, 1], 400)
axs[0].plot(np.rad2deg(q3), D4 * np.cos(q3) - A3 * np.sin(q3), color=C1)
axs[0].axvline(np.rad2deg(Q3_ELBOW_SING), color=C2, ls="--",
               label=fr"$q_3$={np.rad2deg(Q3_ELBOW_SING):.2f}°")
axs[0].axhline(0, color="k", lw=0.6)
axs[0].set_xlabel(r"$q_3$ [deg]"); axs[0].set_ylabel(r"$d_4\cos q_3 - a_3\sin q_3$ [mm]")
axs[0].set_title("(a) Elbow factor"); axs[0].legend(fontsize=8)
q5 = np.linspace(QLIM[4, 0], QLIM[4, 1], 400)
axs[1].plot(np.rad2deg(q5), np.sin(q5), color=C1)
axs[1].axvline(0, color=C2, ls="--", label=r"$q_5=0$ (wrist singular)")
axs[1].set_xlabel(r"$q_5$ [deg]"); axs[1].set_ylabel(r"$\sin q_5$")
axs[1].set_title("(b) Wrist factor"); axs[1].legend(fontsize=8)
# manipulability over (q2,q3) for q1=0,q4=0,q5=pi/4 -> plotted at wrist centre
g2 = np.linspace(QLIM[1, 0], QLIM[1, 1], 220)
g3 = np.linspace(QLIM[2, 0], QLIM[2, 1], 220)
XX, ZZ, WW = [], [], []
for a in g2:
    for b in g3:
        q = np.array([0, a, b, 0, pi / 4, pi])
        pw = wrist_centre(q)
        XX.append(pw[0]); ZZ.append(pw[2])
        WW.append(manipulability(q, tool=False, translational=True))
sc = axs[2].scatter(XX, ZZ, c=np.array(WW) / 1e4, s=1.5, cmap="magma")
plt.colorbar(sc, ax=axs[2], label=r"$w_v$ [$10^4$ mm$^3$]")
axs[2].axvline(0, color="c", ls=":", label="J1 axis (shoulder sing.)")
axs[2].set_xlabel("wrist centre x [mm]"); axs[2].set_ylabel("z [mm]")
axs[2].set_aspect("equal"); axs[2].legend(fontsize=7, loc="lower left")
axs[2].set_title("(c) Translational manipulability")
fig.tight_layout(); fig.savefig("figures/singularities.png"); plt.close(fig)

# singular poses picture
fig = plt.figure(figsize=(12, 3.8))
sing_poses = {
    "Wrist ($q_5=0$, standby)": Q_STANDBY,
    f"Elbow ($q_3={np.rad2deg(Q3_ELBOW_SING):.1f}°$, arm stretched)":
        np.array([0, np.deg2rad(-60), Q3_ELBOW_SING, 0, np.deg2rad(40), pi]),
}
# shoulder: find q2,q3 with wrist centre on J1 axis
from scipy.optimize import brentq
q2s = np.deg2rad(-130.0)
f_rw = lambda b: wrist_centre([0, q2s, b, 0, 0, 0])[0]
grid = np.linspace(QLIM[2, 0], QLIM[2, 1], 400)
vals = [f_rw(b) for b in grid]
k = next(i for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0)
q3s = brentq(f_rw, grid[k], grid[k + 1], xtol=1e-14)
best = (0.0, q2s, q3s)
sing_poses["Shoulder (wrist centre on J1 axis)"] = np.array(
    [0, q2s, q3s, 0, np.deg2rad(40), pi])
res["shoulder_sing_example_deg"] = np.rad2deg([best[1], best[2]]).round(2).tolist()
for k, (name, q) in enumerate(sing_poses.items()):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    draw_robot(ax, q, C2)
    ax.plot([0, 0], [0, 0], [0, 420], "c:", lw=1)
    ax.set_xlim(-200, 350); ax.set_ylim(-275, 275); ax.set_zlim(0, 450)
    ax.view_init(elev=8, azim=-90)
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("x [mm]"); ax.set_zlabel("z [mm]"); ax.set_yticks([])
    res.setdefault("sing_cond", {})[name] = float(np.linalg.cond(jacob0(q)))
fig.savefig("figures/singular_poses.png"); plt.close(fig)

# ------------------------------------------------ recommended home pose
from parol6.jacobian import det_factors
L3 = np.hypot(A3, D4)


def pose_health(q):
    r_w, elbow, wrist = det_factors(q)
    margin = min(min(q[i] - QLIM[i, 0], QLIM[i, 1] - q[i]) for i in range(6))
    return {"q_deg": np.rad2deg(q).round(2).tolist(),
            "r_w_mm": round(float(r_w), 2),
            "elbow_pct_of_max": round(float(100 * abs(elbow) / L3), 1),
            "sin_q5": round(float(abs(wrist)), 3),
            "det_J": round(float(det_analytic(q)), 1),
            "cond_J": float(np.linalg.cond(jacob0(q))),
            "min_joint_limit_margin_deg": round(float(np.rad2deg(margin)), 1),
            "tcp_mm": np.round(fkine(q)[:3, 3], 2).tolist()}


res["standby_health"] = pose_health(Q_STANDBY)
res["home_health"] = pose_health(Q_HOME)

q5s = np.deg2rad(np.linspace(-90, 90, 361))
dets = [det_analytic(np.r_[Q_STANDBY[:4], q5, Q_STANDBY[5]]) for q5 in q5s]
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(np.rad2deg(q5s), np.array(dets) / 1e6, color=C1)
ax.axvspan(-90, 90, color=C3, alpha=0.06)
ax.plot(0, 0, "o", color=C2, ms=7, label="manufacturer standby ($q_5=0$)")
ax.plot(45, det_analytic(Q_HOME) / 1e6, "s", color=C3, ms=7,
        label="recommended home ($q_5=45^\\circ$)")
ax.set_xlabel("$q_5$ [deg]  (other joints at standby)")
ax.set_ylabel(r"$\det\mathbf{J}$ [$10^6$]")
ax.set_xlim(-90, 90); ax.legend(fontsize=8, loc="upper left")
ax.set_title("Moving the home pose off the wrist singularity")
fig.savefig("figures/home_pose.png"); plt.close(fig)

# MDH table check printout
with open("results/results.json", "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
