"""
exp_cost_ratio.py -- E2 (R2.10): how large must c_s/c_h be for the MPC optimum to be the zero-stockout schedule?

c_s = c_T = r, c_h = 1.  For each ratio r the MPC (horizon H, long enough not to be the limiting factor) is solved
on the baseline case; we report shortage, excess, the distance to backward-fill, and the threshold ratio r*
(smallest r with zero shortage), located by bisection.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

import model as M
import exp_mpc as X
from model import CFG_MAIN as CFG

OUT = os.environ.get("OUT", "out")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
H = 25                                   # >= H_min = 19 and >= H* = 21: the horizon is not the limiting factor
RATIOS = [1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100, 200, 500]


def solve(r):
    cfg = CFG.with_(c_s=float(r), c_T=float(r), c_h=1.0)
    pi = X.run_mpc(cfg, H, cfg.pi_max)
    ev = X.evaluate(cfg, pi)
    w = M.window_quantities(cfg, cfg.pi_max)
    res_bf = M.simulate(cfg, w["pi"])
    mt_bf = M.metrics(cfg, res_bf, w["pi"])
    return dict(r=r, short=ev["short"], excess=ev["excess"], J=ev["J"], J_bf=mt_bf["J_raw"],
                peak_short=ev["peak_short"], dev=float(np.abs(pi - w["pi"]).max()), pi=pi, bf=w["pi"],
                total=float(pi.sum()), res=ev["res"], excess_bf=mt_bf["excess_all"])


def is_zero(row):                        # "solved" = shortage <= 1 dose-day, as in Sec. 5.3
    return row["short"] <= X.TOL


def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    rows = [solve(r) for r in RATIOS]
    for q in rows:
        print(f"r={q['r']:>6}: unmet={q['short']/CFG.NM:.5f} excess={q['excess']/CFG.NM:.4f} "
              f"max|pi-pi_BF|={q['dev']:.1f}  zero-shortage={is_zero(q)}", flush=True)
    # bisection (log scale) between the last non-solving and the first solving ratio
    lo = max([q["r"] for q in rows if not is_zero(q)], default=None)
    hi = min([q["r"] for q in rows if is_zero(q) and (lo is None or q["r"] > lo)], default=None)
    r_star = None
    if lo is not None and hi is not None:
        a, b = float(lo), float(hi)
        for _ in range(9):
            mid = float(np.sqrt(a * b))
            if is_zero(solve(mid)):
                b = mid
            else:
                a = mid
        r_star = b
    elif lo is None:
        r_star = float(RATIOS[0])
    print("threshold ratio r* =", r_star)
    M.write_csv(os.path.join(TAB, "tab_cost_ratio_sweep.csv"),
                ["c_s_over_c_h", "unmet_dose_days_over_Nm", "excess_dose_days_over_Nm", "zero_shortage",
                 "max_abs_dev_from_backward_fill_units", "J", "J_over_J_BF", "total_production", "peak_shortage_units"],
                [[q["r"], f"{q['short']/CFG.NM:.5f}", f"{q['excess']/CFG.NM:.5f}", int(is_zero(q)), f"{q['dev']:.1f}",
                  f"{q['J']:.0f}", f"{q['J']/q['J_bf']:.4f}", f"{q['total']:.0f}", f"{q['peak_short']:.0f}"] for q in rows])
    M.write_csv(os.path.join(TAB, "tab_cost_ratio_threshold.csv"), ["quantity", "value"],
                [["horizon H used", H], ["threshold ratio r* (smallest ratio with unmet <= 1 dose-day)", f"{r_star:.3f}" if r_star else "n/a"],
                 ["largest tested ratio without zero shortage", lo if lo is not None else "none"],
                 ["smallest tested ratio with zero shortage", hi if hi is not None else "none"]])

    # figure: unmet and excess vs ratio, plus production profiles for three ratios
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)
    rr = np.array([q["r"] for q in rows], float)
    a1.semilogx(rr, [q["short"] / CFG.NM for q in rows], "o-", color="#d62728", label=r"unmet $\sum E^-/(Nm)$")
    a1.semilogx(rr, [q["excess"] / CFG.NM for q in rows], "s-", color="#1f77b4", label=r"excess $\sum E^+/(Nm)$")
    if r_star:
        a1.axvline(r_star, color="k", ls="--", lw=1.0)
        a1.text(r_star * 1.1, a1.get_ylim()[1] * 0.55, rf"$r^\ast\approx{r_star:.1f}$", fontsize=9)
    a1.axvline(100, color="0.6", ls=":", lw=1.0)
    a1.set_xlabel(r"cost ratio $c_s/c_h$"); a1.set_ylabel(r"dose-days $/\,(Nm)$"); a1.grid(alpha=0.25)
    a1.set_title("(a) MPC outcome versus cost ratio")
    a1.legend(frameon=False, fontsize=8, loc=(0.08, 0.25))
    pick = [q for q in rows if q["r"] in (1, 3, 100)]
    tt = np.arange(CFG.T)
    a2.plot(tt, rows[0]["bf"] / CFG.NM, color="k", lw=2.0, ls=(0, (5, 2)), label="backward-fill")
    for q, c in zip(pick, ("#9467bd", "#ff7f0e", "#2ca02c")):
        a2.plot(tt, q["pi"] / CFG.NM, color=c, lw=1.5, label=rf"MPC $c_s/c_h={q['r']}$")
    a2.set_xlabel("day"); a2.set_ylabel(r"$\pi(t)/(Nm)$"); a2.grid(alpha=0.25); a2.set_xlim(10, 55)
    a2.set_title("(b) production profile")
    a2.legend(frameon=True, facecolor="white", edgecolor="0.8", framealpha=0.9, fontsize=7.5, loc=(0.37,0.07))
    fig.savefig(os.path.join(FIG, "cost_ratio_threshold.pdf")); plt.close(fig)

if __name__ == "__main__":
    main()
