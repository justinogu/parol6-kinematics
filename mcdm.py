"""
Weighted multi-criteria decision matrix (MCDM) for the candidate arms,
with weight-sensitivity analysis.  Outputs results/mcdm.json, figures/mcdm*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
arms = ["Thor", "BCN3D Moveo", "EEZYbotARM MK2", "AR4-MK5", "Niryo One", "PAROL6"]

# --- quantitative data (sources/assumptions documented in the report) ------
cost_eur = np.array([350, 450, 60, 1650, 1800, 1042])  # PAROL6 from bom.py     # per unit, DIY / list
payload_kg = np.array([0.75, 0.25, 0.15, 1.9, 0.3, 0.5])  # conservative (full ws)
repeat_mm = np.array([1.0, 2.0, 3.0, 0.2, 0.5, 0.2])      # claimed / estimated


def lin(x, higher_better=True, log=False):
    x = np.log(x) if log else x.astype(float)
    s = (x - x.min()) / (x.max() - x.min())
    return 1 + 4 * (s if higher_better else 1 - s)


# --- criteria: (group, name, weight, scores[arms]) -------------------------
C = [
    ("Buildability & Cost", "C1 Unit cost", 0.15, lin(cost_eur, False, True)),
    ("Buildability & Cost", "C2 Printability / custom-part sourcing", 0.08,
     np.array([5, 5, 5, 2, 2, 4])),
    ("Buildability & Cost", "C3 Assembly effort", 0.07, np.array([3, 4, 5, 2, 3, 3])),
    ("Rigidity & Accuracy", "C4 Repeatability", 0.10, lin(repeat_mm, False, True)),
    ("Rigidity & Accuracy", "C5 Payload", 0.08, lin(payload_kg)),
    ("Rigidity & Accuracy", "C6 Transmission & feedback", 0.07,
     np.array([2, 2, 1, 5, 3, 4])),
    ("Modularity & Maintainability", "C7 COTS / spare availability", 0.08,
     np.array([4, 4, 5, 3, 2, 4])),
    ("Modularity & Maintainability", "C8 Modular joints & serviceability", 0.07,
     np.array([3, 3, 2, 4, 3, 4])),
    ("Lab Suitability", "C9 ROS 2 / Python / sim stack", 0.12,
     np.array([3, 2, 1, 4, 3, 5])),
    ("Lab Suitability", "C10 6-DoF spherical wrist (teaching value)", 0.08,
     np.array([5, 2, 1, 5, 4, 5])),
    ("Lab Suitability", "C11 Bench safety (mass, power, E-stop)", 0.05,
     np.array([3, 3, 5, 2, 4, 4])),
    ("Lab Suitability", "C12 Documentation & community", 0.05,
     np.array([4, 3, 3, 5, 3, 4])),
]
W = np.array([c[2] for c in C]); assert abs(W.sum() - 1) < 1e-12
S = np.array([c[3] for c in C])                     # (criteria, arms)
total = W @ S
rank = np.argsort(-total)
groups = list(dict.fromkeys(c[0] for c in C))
gidx = {g: [i for i, c in enumerate(C) if c[0] == g] for g in groups}
group_scores = {g: (W[gidx[g]] @ S[gidx[g]]).tolist() for g in groups}

# --- sensitivity 1: scale one group weight from 0.5x to 1.5x ---------------
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
colors = plt.cm.tab10(np.arange(len(arms)))
x = np.arange(len(arms))
bottom = np.zeros(len(arms))
for g, col in zip(groups, ["#1f4e79", "#c0504d", "#4f9a59", "#e69f00"]):
    v = np.array(group_scores[g]); axs[0].bar(x, v, bottom=bottom, label=g, color=col)
    bottom += v
for i, t in enumerate(total):
    axs[0].text(i, t + 0.05, f"{t:.2f}", ha="center", fontsize=9)
axs[0].set_xticks(x, arms, rotation=20); axs[0].set_ylabel("weighted score (max 5)")
axs[0].legend(fontsize=7, loc="upper left"); axs[0].set_ylim(0, 5)
axs[0].set_title("(a) Weighted MCDM score by criterion group")

rng = np.random.default_rng(1)
wins = np.zeros(len(arms))
NMC = 20000
gw0 = np.array([W[gidx[g]].sum() for g in groups])
for _ in range(NMC):
    gw = rng.dirichlet(gw0 * 40)                     # perturb group weights
    Wp = np.concatenate([W[gidx[g]] / W[gidx[g]].sum() * gw[k]
                         for k, g in enumerate(groups)])
    order = np.concatenate([gidx[g] for g in groups])
    tot = Wp @ S[order]
    wins[np.argmax(tot)] += 1
axs[1].bar(x, 100 * wins / NMC, color=colors)
axs[1].set_xticks(x, arms, rotation=20); axs[1].set_ylabel("% of trials ranked 1st")
axs[1].set_title("(b) Monte-Carlo weight perturbation (Dirichlet)")
fig.tight_layout(); fig.savefig("figures/mcdm.png"); plt.close(fig)

# one-at-a-time sweep of the rigidity weight (PAROL6 vs AR4 break-even)
sweep = []
for f in np.linspace(0.5, 3.0, 251):
    gw = gw0.copy(); gw[1] *= f; gw /= gw.sum()
    Wp = np.zeros_like(W)
    for k, g in enumerate(groups):
        Wp[gidx[g]] = W[gidx[g]] / W[gidx[g]].sum() * gw[k]
    t = Wp @ S
    sweep.append((float(gw[1]), float(t[5]), float(t[3])))
be = next((s for s in sweep if s[2] > s[1]), None)

out = dict(arms=arms, weights=W.tolist(), criteria=[c[1] for c in C],
           groups=groups, scores=S.round(2).tolist(), total=total.round(3).tolist(),
           ranking=[arms[i] for i in rank], group_scores=group_scores,
           mc_win_pct=dict(zip(arms, (100 * wins / NMC).round(1).tolist())),
           rigidity_weight_breakeven=be)
json.dump(out, open("results/mcdm.json", "w"), indent=2)
print(json.dumps({k: out[k] for k in ("total", "ranking", "mc_win_pct",
                                      "rigidity_weight_breakeven")}, indent=2))
for c in C:
    print(f"{c[1]:45s} {c[2]:.2f} " + " ".join(f"{v:4.2f}" for v in c[3]))
