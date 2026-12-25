# PAROL6 Kinematic Analysis — MECH522 Principles of Robotics (METU NCC, 2026-27 Fall)

Modified Denavit–Hartenberg model, closed-form inverse kinematics, geometric Jacobian and
singularity analysis of the open-source **PAROL6** 6-DoF desktop robot arm, plus the
MCDM selection study and BOM/print-plan calculations used in the project report.

## Layout
```
parol6/
  model.py      modified-DH table, joint limits, FK, wrist-centre position
  ik.py         closed-form IK (spherical-wrist decoupling, up to 8 branches)
  jacobian.py   geometric Jacobian, manipulability, analytic det(J)
symbolic_derivation.py   SymPy derivation: T_{i-1,i}, p_w, R_36, det(J) factorisation
run_analysis.py          verification (vs Robotics Toolbox), workspace, IK trajectories,
                         singularities -> figures/, results/results.json
frames_plot.py           frame-assignment figure
mcdm.py                  weighted decision matrix + Monte-Carlo weight sensitivity
bom.py                   per-unit BOM cost and print-time/mass summary
demo_live.py             live animation for the presentation (--gif to save)
```

## Run
```bash
pip install -r requirements.txt
python symbolic_derivation.py   # ~1-2 min
python run_analysis.py          # ~20 s
python frames_plot.py
python mcdm.py
python bom.py
python demo_live.py             # interactive demo
```

## Key results
| Check | Result |
|---|---|
| FK vs official standard-DH model (Robotics Toolbox), 2000 random q | max abs error 1.7e-13 mm |
| Geometric Jacobian vs RTB / finite differences | 2.3e-13 / 1.0e-7 |
| IK round trip, 2000 random q (all branches) | pos. err 4.9e-12 mm, rot. err 1.1e-13 rad, 100 % recovered |
| det J (analytic) | `a2 * r_w * (d4 cos q3 - a3 sin q3) * sin q5` |
| Line / circle tracking (200 pts each) | < 2e-13 mm, within joint limits |
| Manufacturer standby q=(0,-90,180,0,0,180)° | wrist-singular: det J = 0 |
| Recommended home q=(0,-90,180,0,45,180)° | det J = 4.48e6, cond(J) ≈ 1.07e3, ≥ 45° from every joint limit |

Link dimensions: PAROL6 documentation (Source Robotics), standard pneumatic gripper.

## Recommended home pose
The manufacturer's standby pose puts q5 at 0°, which is exactly the wrist singularity
(sin q5 = 0, so det J = 0). Its shoulder term (wrist centre 199.8 mm from the J1 axis) and
elbow term (97 % of its maximum) are already healthy, so only q5 needs to move.
`parol6.model.Q_HOME` tilts q5 to 45°: sin q5 rises to 0.71, det J goes from 0 to 4.48e6,
and q5 sits in the middle of its ±90° range. Use it as the start pose for Cartesian moves.
`run_analysis.py` reports both poses under `standby_health` / `home_health` and plots
det J against q5 in `figures/home_pose.png`.
