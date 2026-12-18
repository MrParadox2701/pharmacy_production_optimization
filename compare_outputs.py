"""Compare the tables in out/ with the reference tables used in the manuscript."""
import csv
import math
import os
import sys


def same(a, b, tol=1e-6):
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isclose(x, y, rel_tol=tol, abs_tol=1e-6)


bad = []
ref = "reference_tables"
for name in sorted(os.listdir(ref)):
    new = os.path.join("out", "tables", name)
    if not os.path.exists(new):
        bad.append(name + " (missing)")
        continue
    A = list(csv.reader(open(os.path.join(ref, name))))
    B = list(csv.reader(open(new)))
    if len(A) != len(B) or any(len(r) != len(s) or not all(map(same, r, s)) for r, s in zip(A, B)):
        bad.append(name)
print(len(os.listdir(ref)), "tables checked;", len(bad), "differ")
for b in bad:
    print("  ", b)
sys.exit(1 if bad else 0)
