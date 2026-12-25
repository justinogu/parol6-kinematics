"""
Symbolic derivation (SymPy) of the PAROL6 modified-DH forward kinematics,
wrist-centre position, R_36 and the Jacobian determinant factorisation.
Writes results to results/symbolic.txt and LaTeX snippets to results/*.tex
"""
import os
import sympy as sp

os.makedirs("results", exist_ok=True)
q = sp.symbols("q1:7", real=True)
d1, a1, a2, a3, d4, d6, a7 = sp.symbols("d_1 a_1 a_2 a_3 d_4 d_6 a_7", real=True)
pi = sp.pi


def mdh(al, a, th, d):
    ca, sa = sp.cos(al), sp.sin(al)
    ct, st = sp.cos(th), sp.sin(th)
    return sp.Matrix([[ct, -st, 0, a],
                      [st * ca, ct * ca, -sa, -sa * d],
                      [st * sa, ct * sa, ca, ca * d],
                      [0, 0, 0, 1]])


rows = [(0, 0, q[0], d1), (-pi / 2, a1, q[1], 0), (pi, a2, q[2], 0),
        (pi / 2, a3, q[3], d4), (-pi / 2, 0, q[4], 0), (pi / 2, 0, q[5], d6)]
A = [sp.simplify(mdh(*r)) for r in rows]
T = [sp.eye(4)]
for Ai in A:
    T.append(sp.simplify(T[-1] * Ai))

Ttool = sp.Matrix([[1, 0, 0, a7], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
T0T = sp.simplify(T[6] * Ttool)

out = []
for i, Ai in enumerate(A, 1):
    out.append(f"T_{i-1}{i} =\n{sp.pretty(Ai)}\n")
    with open(f"results/A{i}.tex", "w") as f:
        f.write(sp.latex(Ai))
pw = sp.simplify(T[4][:3, 3])
R36 = sp.simplify(T[3][:3, :3].T * T[6][:3, :3])
out.append(f"p_w =\n{sp.pretty(pw)}\n")
out.append(f"R_36 =\n{sp.pretty(R36)}\n")
with open("results/R36.tex", "w") as f:
    f.write(sp.latex(R36))
with open("results/pw.tex", "w") as f:
    f.write(sp.latex(pw))

# Full end-effector matrix entries (written to file, long)
with open("results/T0T_entries.txt", "w") as f:
    for r in range(3):
        for c in range(4):
            f.write(f"T0T[{r+1},{c+1}] = {sp.simplify(T0T[r, c])}\n")

# Jacobian about the wrist centre -> block lower-triangular
z = [T[i][:3, 2] for i in range(1, 7)]
o = [T[i][:3, 3] for i in range(1, 7)]
Jv = sp.Matrix.hstack(*[z[i].cross(pw - o[i]) for i in range(3)])
Jw = sp.Matrix.hstack(*[z[i] for i in range(3, 6)])
detJv_raw = Jv.det().subs(q[0], 0)          # det is independent of q1
detJv = sp.factor(sp.trigsimp(sp.expand_trig(sp.simplify(detJv_raw))))
r_w = a1 + a2*sp.cos(q[1]) + a3*sp.cos(q[1]-q[2]) - d4*sp.sin(q[1]-q[2])
elbow_term = d4*sp.cos(q[2]) - a3*sp.sin(q[2])        # = L3*sin(phi - q3)
cands = {s_: sp.expand(sp.expand_trig(detJv - s_*a2*r_w*elbow_term)) for s_ in (1, -1)}
sign = [s_ for s_, v in cands.items() if sp.simplify(v) == 0]
out.append(f"det(J11) = {sign} * a2 * r_w * (d4*cos(q3) - a3*sin(q3))   [verified symbolically: {bool(sign)}]\n")
detJw = sp.simplify(Jw.det())
out.append(f"det(J11) (arm, about wrist centre) = {detJv}\n")
out.append(f"det(J22) (wrist)                   = {detJw}\n")
with open("results/detJ.tex", "w") as f:
    f.write(sp.latex(detJv) + "\n" + sp.latex(detJw))

txt = "\n".join(out)
open("results/symbolic.txt", "w").write(txt)
print(txt)
