"""
exp_scaling.py -- E4 (R2.12, R3): what rho and m do.

rho (share of infected patients who demand this producer's drug) and m (units per course) enter the plant only through
the product rho*m: the requirement is L(s) = rho*m * sum I_k, and backward-fill is positively homogeneous of degree one in
(L, pi_max, s0).  So (pi, Ph, E) scale by lambda when (rho*m, pi_max, s0) scale by lambda; every *normalised* result
(windows, horizons, stock as a share of the requirement) depends on rho, m and pi_max only through the cap slack
sigma = pi_max / pi_feas, with pi_feas proportional to rho*m.
Outputs: tab_scaling_rho.csv (fixed pi_max = 75,000), tab_scaling_m.csv, tab_scaling_invariance.csv.
"""
import os
import numpy as np

import model as M
from model import CFG_MAIN as CFG

OUT = os.environ.get("OUT", "out")
TAB = os.path.join(OUT, "tables")
HDR = ["value", "peak_requirement", "total_requirement", "pi_feas", "slack_sigma", "ceiling_binds", "s_a", "u_star", "W", "H_min",
       "peak_Ph", "peak_Ph_share_of_total_requirement", "max_shortage_units"]


def case(cfg, cap):
    c = cfg.with_(pi_max=cap)
    free = M.requirement(c)
    f = M.feasibility(c, cap=cap)
    w = M.window_quantities(c, cap)
    pi = w["pi"]
    res = M.simulate(c, pi)
    E = res["Ph"] - c.m * res["Pr"]
    return dict(free=free, f=f, w=w, res=res, pi=pi, peak=float(free.max()), tot=float(free.sum()),
                bind=bool((free > cap).any()), maxshort=float(max(0.0, -E.min())))


def row(val, d):
    w = d["w"]
    return [val, f"{d['peak']:.0f}", f"{d['tot']:.0f}", f"{d['f']['pi_feas']:.0f}", f"{d['f']['slack']:.3f}", int(d["bind"]),
            "" if w["s_a"] is None else w["s_a"], "" if w["u_star"] is None else w["u_star"], w["W"],
            "" if w["H_min"] is None else w["H_min"], f"{d['res']['Ph'].max():.0f}", f"{d['res']['Ph'].max()/d['tot']:.4f}",
            f"{d['maxshort']:.2e}"]


def main():
    os.makedirs(TAB, exist_ok=True)
    cap0 = CFG.pi_max
    base = case(CFG, cap0)
    M.write_csv(os.path.join(TAB, "tab_scaling_rho.csv"), HDR,
                [row(r, case(CFG.with_(rho=r), cap0)) for r in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6)])
    M.write_csv(os.path.join(TAB, "tab_scaling_m.csv"), HDR,
                [row(mm, case(CFG.with_(m=mm), cap0)) for mm in (5.0, 10.0, 14.0, 20.0)])
    # invariance: scale (rho, pi_max) -> the normalised results are identical
    rows = []
    for r in (0.05, 0.1, 0.15, 0.2, 0.4, 0.6):
        lam = r / CFG.rho
        d = case(CFG.with_(rho=r), cap0 * lam)
        dev_pi = np.abs(d["pi"] / lam - base["pi"]).max() / base["pi"].max()
        dev_ph = np.abs(d["res"]["Ph"] / lam - base["res"]["Ph"]).max() / base["res"]["Ph"].max()
        same_w = (d["w"]["s_a"], d["w"]["u_star"], d["w"]["H_min"]) == (base["w"]["s_a"], base["w"]["u_star"], base["w"]["H_min"])
        rows.append([f"rho={r}, pi_max={cap0*lam:,.0f}", f"{dev_pi:.1e}", f"{dev_ph:.1e}", int(same_w), f"{d['f']['slack']:.6f}"])
    for mm in (5.0, 20.0):
        lam = mm / CFG.m
        d = case(CFG.with_(m=mm), cap0 * lam)
        dev_pi = np.abs(d["pi"] / lam - base["pi"]).max() / base["pi"].max()
        dev_ph = np.abs(d["res"]["Ph"] / lam - base["res"]["Ph"]).max() / base["res"]["Ph"].max()
        same_w = (d["w"]["s_a"], d["w"]["u_star"], d["w"]["H_min"]) == (base["w"]["s_a"], base["w"]["u_star"], base["w"]["H_min"])
        rows.append([f"m={mm}, pi_max={cap0*lam:,.0f}", f"{dev_pi:.1e}", f"{dev_ph:.1e}", int(same_w), f"{d['f']['slack']:.6f}"])
    M.write_csv(os.path.join(TAB, "tab_scaling_invariance.csv"),
                ["case (baseline: rho=0.3, m=10, pi_max=75,000)", "max rel. dev. of pi/lambda", "max rel. dev. of Ph/lambda",
                 "same (s_a, u*, H_min)", "slack"], rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
