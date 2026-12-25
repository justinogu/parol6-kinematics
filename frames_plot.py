"""Plot the modified-DH frame assignment {0}..{6},{T} at the zero/standby pose."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from parol6.model import fkine_all, Q_STANDBY

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), subplot_kw=dict(projection="3d"))
for ax, (q, ttl) in zip(axs, [(np.zeros(6), r"(a) all $q_i=0$ (DH zero pose)"),
                              (Q_STANDBY, "(b) standby  q=(0,-90,180,0,0,180)°")]):
    Ts = fkine_all(q)
    P = np.array([T[:3, 3] for T in Ts])
    ax.plot(*P.T, "-", color="0.6", lw=4, alpha=0.6)
    for i, T in enumerate(Ts):
        o = T[:3, 3]; L = 45
        for k, c in ((0, "r"), (2, "b")):
            e = o + L * T[:3, k]
            ax.quiver(*o, *(e - o), color=c, lw=1.4, arrow_length_ratio=0.25)
        lab = "T" if i == 7 else str(i)
        off = np.array([8, 8, 8]) * (1 + 0.6 * (i % 2))
        ax.text(*(o + off), f"{{{lab}}}", fontsize=8, weight="bold")
    ax.set_xlabel("x0 [mm]"); ax.set_ylabel("y0 [mm]"); ax.set_zlabel("z0 [mm]")
    lo, hi = P.min(0) - 60, P.max(0) + 60; c = (lo + hi) / 2; r = (hi - lo).max() / 2
    ax.set_xlim(c[0]-r, c[0]+r); ax.set_ylim(c[1]-r, c[1]+r); ax.set_zlim(max(0,c[2]-r), c[2]+r)
    ax.view_init(elev=18, azim=-60); ax.set_title(ttl, fontsize=10)
axs[0].text2D(0.0, -0.02, "red = $x_i$, blue = $z_i$ (joint axis)", transform=axs[0].transAxes, fontsize=8)
fig.tight_layout(); fig.savefig("figures/frames.png", dpi=150)
