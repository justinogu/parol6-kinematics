"""
Live simulation demo for the presentation.

    python demo_live.py            # interactive window (needs a GUI backend)
    python demo_live.py --gif      # save figures/demo_circle.gif instead

The TCP follows a circle and then a straight line with the tool pointing down;
joint angles come from the closed-form IK in parol6/ik.py at every frame.
"""
import sys
import numpy as np
import matplotlib
if "--gif" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from parol6.model import fkine_all
from parol6.ik import ik

R = np.diag([1.0, -1.0, -1.0])
th = np.linspace(0, 2 * np.pi, 90)
path = np.r_[np.c_[230 + 60 * np.cos(th), 60 * np.sin(th), np.full_like(th, 100)],
             np.linspace([290, 0, 100], [200, -100, 180], 40)]
qs, q = [], None
for p in path:
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    q = ik(T, q); qs.append(q)

fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(111, projection="3d")
ax.plot(*path.T, "k--", lw=0.8)
arm, = ax.plot([], [], [], "-o", lw=3, color="#1f4e79", ms=4)
trace, = ax.plot([], [], [], color="#c0504d", lw=2)
txt = ax.text2D(0.02, 0.95, "", transform=ax.transAxes, family="monospace", fontsize=8)
ax.set_xlim(-50, 350); ax.set_ylim(-200, 200); ax.set_zlim(0, 400)
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
ax.set_title("PAROL6 closed-form IK tracking")
done = []


def update(k):
    pts = np.array([T[:3, 3] for T in fkine_all(qs[k])])
    arm.set_data(pts[:, 0], pts[:, 1]); arm.set_3d_properties(pts[:, 2])
    done.append(pts[-1]) if k else done.clear() or done.append(pts[-1])
    d = np.array(done)
    trace.set_data(d[:, 0], d[:, 1]); trace.set_3d_properties(d[:, 2])
    txt.set_text("q = " + " ".join(f"{a:7.1f}" for a in np.rad2deg(qs[k])))
    return arm, trace, txt


anim = FuncAnimation(fig, update, frames=len(qs), interval=40)
if "--gif" in sys.argv:
    anim.save("figures/demo_circle.gif", writer=PillowWriter(fps=25))
else:
    plt.show()
