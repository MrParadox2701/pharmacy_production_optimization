"""
exp_sweep.py -- E1: the (n_i, n_d) sweep (R2.2, R3).

n_i = number of infectious compartments (infection-to-diagnosis delay, days)
n_d = delivery lead time from ready-to-ship stock to the pharmacy (days);   k = n_i - n_d
Regimes (Sec. 4.10):  n_d < n_i : k >= 1, feedforward trigger exists
                      n_d = n_i : k = 0, trigger = the infection event (needs a real-time infection signal)
                      n_d > n_i : k < 0, trigger would precede infection (insufficient warning)

R0 = 1.5 is held fixed, so beta = R0 / n_i changes with n_i.  The horizon T is set per scenario from the
epidemic length (99.9% of the requirement + n_d + 2 days).  The ceiling keeps the baseline relation
pi_max / peak requirement = 75,000 / 101,882 so that every scenario has a comparable binding cap.
For k >= 1 we verify zero stockout, the identity and H_min = |W| + n_d against an MPC horizon sweep;
for k <= 0 we show what the best realisable rule achieves (trigger = real-time infection inflow F_t).
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

import model as M
import exp_mpc as X
from model import CFG_MAIN as BASE

OUT = os.environ.get("OUT", "out")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
CAP_RATIO = 75_000.0 / 101_882.0         # baseline cap / peak requirement
PAIRS_OK = [(ni, nd) for ni in range(2, 6) for nd in range(1, ni)]          # k >= 1
PAIRS_BAD = [(3, 3), (3, 4), (4, 4), (4, 5)]                                # k = 0 and k < 0


def scenario(ni, nd):
    c0 = BASE.with_(n_i=ni, n_d=nd, check_k=False, T=400)
    day = M.completion_day(c0.with_(T=400, check_k=False), frac=0.999)
    T = int(day + nd + 2)
    cfg = BASE.with_(n_i=ni, n_d=nd, T=T, check_k=False)
    return cfg


def requirement_from_inflow(cfg, shift=0):
    """rho*m*F_t where F_t = new infections computed in step t (= I_{1,t+1})."""
    I = M.epidemic_I(cfg, T=cfg.T + 2)
    return cfg.rho * cfg.m * I[1 : cfg.T + 1, 0]


def run_ok(ni, nd, do_mpc=True):
    cfg = scenario(ni, nd)
    free = M.requirement(cfg)
    cap = round(CAP_RATIO * free.max(), 0)
    cfg = cfg.with_(pi_max=cap)
    w = M.window_quantities(cfg, cap)
    f = M.feasibility(cfg, cap=cap)
    res = M.simulate(cfg, w["pi"])
    E = res["Ph"] - cfg.m * res["Pr"]
    L = np.cumsum(free)
    out = dict(n_i=ni, n_d=nd, k=ni - nd, beta=cfg.beta, T=cfg.T, peak_req=float(free.max()), cap=cap,
               slack=f["slack"], s_a=w["s_a"], u_star=w["u_star"], W=w["W"], H_min=w["H_min"],
               max_shortage=float(max(0.0, -E.min())), peak_ph=float(res["Ph"].max()),
               peak_ph_share=float(res["Ph"].max() / L[-1]), identity=M.identity_error(cfg, res, w["pi"], L),
               covered=M.covered_fraction(cfg, T=cfg.T, Tmax=3000), H0="", H_cost="")
    if do_mpc:
        Hs = list(range(max(4, w["H_min"] - 6), w["H_min"] + 5))
        sw = X.sweep(cfg, cap, Hs)
        H0 = X.first_solving(sw, Hs)
        Hc, _ = X.cost_minimising(sw, Hs)
        out.update(H0=H0 if H0 is not None else "", H_cost=Hc if Hc is not None else "")
    return out


def run_bad(ni, nd):
    """k <= 0: best realisable rule uses the real-time infection inflow F_t (pi_t = rho m F_t)."""
    cfg = scenario(ni, nd)
    pi = requirement_from_inflow(cfg)
    res = M.simulate(cfg, pi)
    E = res["Ph"] - cfg.m * res["Pr"]
    free_peak = cfg.rho * cfg.m * M.epidemic_I(cfg, T=cfg.T)[:, 0].max()
    return dict(n_i=ni, n_d=nd, k=ni - nd, beta=cfg.beta, T=cfg.T,
                unmet=float(np.maximum(-E, 0).sum() / cfg.NM), peak_short=float(max(0.0, -E.min())),
                peak_short_frac=float(max(0.0, -E.min()) / free_peak), E=E, cfg=cfg)


def main(quick=False):
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    rows = []
    pairs = PAIRS_OK if not quick else [(3, 2), (4, 2)]
    for ni, nd in pairs:
        r = run_ok(ni, nd)
        rows.append(r)
        print(f"(n_i={ni}, n_d={nd}) k={r['k']}  T={r['T']} slack={r['slack']:.2f} |W|={r['W']} H_min={r['H_min']} "
              f"H0={r['H0']} H*={r['H_cost']} max shortage={r['max_shortage']:.2e} identity={r['identity']:.1e}", flush=True)
    M.write_csv(os.path.join(TAB, "tab_sweep_ni_nd.csv"),
                ["n_i", "n_d", "k", "beta", "T_used", "share_of_requirement_in_T", "peak_requirement", "pi_max", "slack",
                 "s_a", "u_star", "W", "H_min_formula", "H0_MPC", "H_star_MPC", "formula_equals_H0", "max_shortage_units",
                 "peak_Ph", "peak_Ph_share_of_total", "identity_err"],
                [[r["n_i"], r["n_d"], r["k"], f"{r['beta']:.4f}", r["T"], f"{r['covered']:.4f}", f"{r['peak_req']:.0f}",
                  f"{r['cap']:.0f}", f"{r['slack']:.3f}", r["s_a"], r["u_star"], r["W"], r["H_min"], r["H0"], r["H_cost"],
                  int(r["H0"] == r["H_min"]) if r["H0"] != "" else "", f"{r['max_shortage']:.2e}", f"{r['peak_ph']:.0f}",
                  f"{r['peak_ph_share']:.4f}", f"{r['identity']:.1e}"] for r in rows])
    bad = [run_bad(ni, nd) for ni, nd in PAIRS_BAD] if not quick else []
    for b in bad:
        print(f"(n_i={b['n_i']}, n_d={b['n_d']}) k={b['k']}  best realisable rule: unmet={b['unmet']:.4f} "
              f"peak shortage={100*b['peak_short_frac']:.1f}% of peak requirement", flush=True)
    M.write_csv(os.path.join(TAB, "tab_sweep_regimes_k_le_0.csv"),
                ["n_i", "n_d", "k", "regime", "trigger", "unmet_dose_days_over_Nm", "peak_shortage_pct_of_peak_requirement"],
                [[b["n_i"], b["n_d"], b["k"], "k=0 (trigger = infection event)" if b["k"] == 0 else "k<0 (trigger precedes infection)",
                  "real-time infection inflow F_t", f"{b['unmet']:.5f}", f"{100*b['peak_short_frac']:.2f}"] for b in bad])
    M.write_csv(os.path.join(TAB, "config_sweep.csv"), ["config", "parameter", "value"],
                [("sweep", "R0", BASE.R0), ("sweep", "cap/peak", f"{CAP_RATIO:.4f}"), ("sweep", "T", "per scenario: day of 99.9% + n_d + 2"),
                 ("sweep", "c_s=c_T / c_h", f"{BASE.c_s}/{BASE.c_h}")])

    # figure: H_min formula vs MPC H0 for all k>=1 pairs; window length vs (n_i, n_d)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.5), constrained_layout=True)
    pred = [r["H_min"] for r in rows]; emp = [r["H0"] for r in rows if r["H0"] != ""]
    lo, hi = min(pred) - 2, max(pred) + 2
    a1.plot([lo, hi], [lo, hi], color="0.5", ls="--", lw=1.1, label=r"$H_0=H_{\min}$")
    for r in rows:
        if r["H0"] == "":
            continue
        a1.scatter(r["H_min"], r["H0"], s=36, color="#1f77b4", zorder=3)
        a1.annotate(f"({r['n_i']},{r['n_d']})", (r["H_min"], r["H0"]), textcoords="offset points", xytext=(4, -10), fontsize=7)
    a1.set_xlim(lo, hi); a1.set_ylim(lo, hi); a1.set_aspect("equal", adjustable="box")
    a1.set_xlabel(r"predicted $H_{\min}=|\mathcal{W}|+n_d$"); a1.set_ylabel(r"MPC zero-shortage horizon $H_0$")
    a1.set_title(r"(a) horizon formula, labels $(n_i,n_d)$",fontsize=10); a1.grid(alpha=0.25); a1.legend(frameon=False, fontsize=8)
    for nd_, mk in ((1, "o"), (2, "s"), (3, "^"), (4, "D")):
        sel = [r for r in rows if r["n_d"] == nd_]
        a2.plot([r["n_i"] for r in sel], [r["W"] for r in sel], marker=mk, label=rf"$n_d={nd_}$")
    a2.set_xlabel(r"$n_i$ (infectious compartments)"); a2.set_ylabel(r"anticipation window $|\mathcal{W}|$ (days)")
    a2.set_xticks([2, 3, 4, 5]); a2.grid(alpha=0.25); a2.legend(frameon=False, fontsize=8)
    a2.set_title(r"(b) window length at the same relative cap", fontsize=10)
    fig.savefig(os.path.join(FIG, "sweep_ni_nd.pdf")); plt.close(fig)
    print("done")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
