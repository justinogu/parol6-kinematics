"""
Per-unit BOM cost estimate and 3-D printing plan for PAROL6 (lab build).
Quantities follow the official PAROL6 BOM; unit prices are Nov-2026 estimates
in EUR (excl. VAT/shipping) unless marked [listed] (vendor list price).
Writes results/bom.json, results/bom_table.tex, results/print_summary.json
"""
import json
import re
import os

os.makedirs("results", exist_ok=True)

BOM = [  # (category, item, qty, unit EUR, note)
    ("Electronics", "PAROL6 control board (STM32F446)", 1, 236.81, "[listed]"),
    ("Electronics", "TMC5160 stepper driver module", 6, 10.00, ""),
    ("Electronics", "24 V 5 A PSU (Mean Well EDR-120-24)", 1, 30.00, ""),
    ("Electronics", "Limit switches ZW12-3 + 3 inductive sensors", 1, 18.00, "set"),
    ("Electronics", "E-stop (NC) + PG7 gland", 1, 7.00, ""),
    ("Electronics", "40 mm 5 V fan, button, GX16/XT30/M8/JST conn., USB-B", 1, 32.00, "set"),
    ("Electronics", "Wiring, sleeving, ferrules", 1, 20.00, "allowance"),
    ("Actuation", "NEMA17 17HS08-1004S (16 Ncm)", 1, 9.00, ""),
    ("Actuation", "NEMA17 17HS16-2004S1 (45 Ncm)", 3, 12.00, ""),
    ("Actuation", "NEMA17 17HS24-2104S (65 Ncm)", 2, 15.00, ""),
    ("Actuation", "EG17 precision planetary gearbox 20:1", 2, 70.00, ""),
    ("Actuation", "EG17 precision planetary gearbox 10:1", 1, 65.00, ""),
    ("Transmission", "HTD3M belts 6 mm (396/342/201/246)", 4, 4.00, ""),
    ("Transmission", "HTD3M pulleys (2x12T, 1x15T)", 3, 4.00, ""),
    ("Transmission", "Shaft couplers 8 mm", 3, 3.00, ""),
    ("Bearings", "AXK3552 thrust needle bearing + washers", 1, 6.00, ""),
    ("Bearings", "Tapered roller bearing HR32906J", 5, 12.00, ""),
    ("Bearings", "Tapered roller bearing HR32907J", 4, 14.00, ""),
    ("Bearings", "Ball bearings 3x8x4 / 3x10x4 (belt tension)", 40, 0.30, ""),
    ("Fasteners", "PAROL6 screw kit (M2-M4 DIN912 etc.)", 1, 58.31, "[listed]"),
    ("Fasteners", "M3 brass inserts, dowel pins, epoxy", 1, 8.00, ""),
    ("End-effector", "Pneumatic gripper MHZ2-16D + 5/2 valve + fittings + tube", 1, 55.00, ""),
    ("Printed", "PETG filament (approx. 2.6 kg incl. supports/waste)", 3, 22.00, "1 kg spools"),
]


def tot(rows):
    return sum(q * p for _, _, q, p, _ in rows)


cats = {}
for r in BOM:
    cats[r[0]] = cats.get(r[0], 0) + r[2] * r[3]
total = tot(BOM)
contingency = 0.10 * total
res = dict(categories={k: round(v, 2) for k, v in cats.items()},
           subtotal=round(total, 2), contingency_10pct=round(contingency, 2),
           unit_total=round(total + contingency, 2),
           printed_share_pct=round(100 * cats["Printed"] / total, 1))

# ------------------------------------------------- print table (official)
# (part, infill %, time h, mass g) -- parts with times given in Print_table.pdf
pt = [("Wrist", 40, "7h51m", 77.65), ("Pneumatic gripper holder", 40, "2h52m", 31),
      ("J5 pulley", 40, "2h", 20), ("J5 part", 30, "10h", 114),
      ("Elbow part", 25, "16h", 215), ("J4 limiter", 80, "2m", 1),
      ("Elbow lid 1", 20, "1h46m", 20), ("Elbow lid 2", 20, "15m", 4),
      ("Upper arm", 35, "18h", 220), ("J3 limit switch lid", 50, "21m", 4),
      ("J3 pulley", 50, "2h42m", 25), ("J3 pulley input", 50, "1h16m", 14),
      ("Upper arm cover", 15, "2h", 34), ("J2 cover", 20, "42m", 10),
      ("J2 bearing backplate", 20, "42m", 10), ("J1 belt cover", 20, "2h", 37),
      ("J2 stepper blocker", 20, "15m", 7), ("J1 turret motor holder", 80, "6h", 53),
      ("J1 turret", 25, "18h", 210), ("J1 lid motor", 25, "51m", 9),
      ("J1 rotation shaft", 50, "3h34m", 31), ("J2 shaft", 50, "4h41m", 43),
      ("Electronics cover", 20, "6h", 80), ("J2 limit switch cover", 25, "13m", 3)]


def hours(s):
    h = re.search(r"(\d+)h", s); m = re.search(r"(\d+)m", s)
    return (int(h.group(1)) if h else 0) + (int(m.group(1)) if m else 0) / 60


t_listed = sum(hours(p[2]) for p in pt)
m_listed = sum(p[3] for p in pt)
# Remaining parts (base, electronics case, pulleys, backplates, covers ~13 parts)
# have no time/mass in the table: estimated from their geometry class.
t_rest, m_rest = 45.0, 700.0
res_print = dict(listed_parts=len(pt), listed_time_h=round(t_listed, 1),
                 listed_mass_g=round(m_listed, 1), est_unlisted_time_h=t_rest,
                 est_unlisted_mass_g=m_rest,
                 total_time_h=round(t_listed + t_rest, 1),
                 total_mass_g=round(m_listed + m_rest, 0))
res["print"] = res_print

with open("results/bom.json", "w") as f:
    json.dump(res, f, indent=2)

# LaTeX table rows
with open("results/bom_table.tex", "w") as f:
    for c, item, q, p, note in BOM:
        item = item.replace("&", r"\&")
        f.write(f"{c} & {item} & {q} & {p:.2f} & {q*p:.2f}"
                f"{' ' + note if note == '[listed]' else ''} \\\\\n")
print(json.dumps(res, indent=2))
