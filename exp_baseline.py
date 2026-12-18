"""
exp_baseline.py -- Sections 5.1-5.2: unconstrained feedforward and capacity-constrained backward-fill.

Figures : unconstrained_people.pdf, unconstrained_drug.pdf, constrained_drug.pdf
          constrained_people.pdf only with --all (identical people side; NOT used in the manuscript)
Tables  : tab_baseline_summary.csv   (every number quoted in Sections 5.1 and 5.2)
"""
import os
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import model as M
from model import CFG_MAIN as CFG

OUT = os.environ.get("OUT", "out")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
N, m, T, n_i, NM = CFG.N, CFG.m, CFG.T, CFG.n_i, CFG.NM
DRUG_LABEL = r"Drug units $/\,(Nm)$"

mpl.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 10,
    "axes.titlesize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.8, "pdf.fonttype": 42, "savefig.dpi": 300})
C = dict(S="#1f77b4", R="#2ca02c", I1="#d62728", I2="#ff7f0e", I3="#9467bd", Pr="#8c564b",
         pi="#000000", Inv="#17becf", Wh="#bcbd22", Ph="#1f77b4", dem="#d62728", cap="#7f7f7f")


def catchup_window(pi, cap):
    sat = np.where(pi >= cap - 1e-6)[0]
    return (int(sat.min()), int(sat.max())) if len(sat) else None


def people_figure(res, title, fname):
    t = np.arange(T + 1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True, constrained_layout=True)
    a1.plot(t, res["S"] / N, color=C["S"], label=r"$S/N$  susceptible")
    a1.plot(t, res["R"] / N, color=C["R"], label=r"$R/N$  recovered")
    a1.set_ylabel("Fraction of population"); a1.set_ylim(-0.03, 1.05)
    a1.set_title("(a) Susceptible and recovered"); a1.legend(loc="center left", frameon=False)
    for j in range(n_i):
        a2.plot(t, res["I"][:, j] / N, color=C[f"I{j+1}"], label=rf"$I_{j+1}/N$")
    a2.plot(t, res["Pr"] / N, color=C["Pr"], ls="--", label=r"$Pr/N$  prescribed queue")
    a2.set_ylabel("Fraction of population"); a2.set_xlabel("Day"); a2.set_xlim(0, T)
    a2.set_title("(b) Infectious stages and prescribed queue")
    a2.legend(loc="upper left", ncol=2, frameon=False)
    a2.set_ylim(0, a2.get_ylim()[1] * 1.12)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def drug_figure(res, pi, pi_free, title, fname, cap=None):
    tp, t = np.arange(T), np.arange(T + 1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True, constrained_layout=True)
    if cap is not None:
        a1.plot(tp, pi_free / NM, color=C["cap"], ls=":", lw=1.6,
                label=r"unconstrained requirement $\rho m I_k/(Nm)$")
        a1.axhline(cap / NM, color="#d62728", lw=1.0, ls="--", label=r"$\pi_{\max}/(Nm)$")
        win = catchup_window(pi, cap)
        if win:
            a1.axvspan(win[0], win[1], color="#ffd966", alpha=0.35, lw=0,
                       label=f"catch-up window (days {win[0]}-{win[1]})")
            a2.axvspan(win[0], win[1], color="#ffd966", alpha=0.35, lw=0)
    a1.plot(tp, pi / NM, color=C["pi"], label=r"$\pi(t)/(Nm)$  production")
    a1.plot(t, res["Inv"] / NM, color=C["Inv"], lw=1.4, label=r"$Inv/(Nm)$")
    a1.plot(t, res["Wh"] / NM, color=C["Wh"], lw=1.4, ls="--", label=r"$Wh/(Nm)$")
    a1.set_ylabel(DRUG_LABEL); a1.set_title("(a) Production and pipeline")
    a1.set_ylim(0, a1.get_ylim()[1] * 1.45); a1.legend(loc="upper left", ncol=1, frameon=False)
    a2.plot(t, res["Ph"] / NM, color=C["Ph"], label=r"$Ph/(Nm)$  pharmacy stock")
    a2.plot(t, m * res["Pr"] / NM, color=C["dem"], ls="--", label=r"$m\,Pr/(Nm)$  demand")
    a2.set_ylabel(DRUG_LABEL); a2.set_xlabel("Day"); a2.set_xlim(0, T)
    a2.set_title("(b) Pharmacy stock versus demand")
    a2.set_ylim(0, a2.get_ylim()[1] * 1.30); a2.legend(loc="upper left", frameon=False)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def cap_case(free, cap):
    """Backward-fill vs direct truncation at a given ceiling; returns the numbers quoted in 5.2."""
    cfg = CFG.with_(pi_max=cap)
    pi_bf = M.backward_fill(np.cumsum(free), cap)
    res_bf = M.simulate(cfg, pi_bf)
    pi_tr = np.minimum(free, cap)
    res_tr = M.simulate(cfg, pi_tr)
    E_bf, E_tr = res_bf["Ph"] - m * res_bf["Pr"], res_tr["Ph"] - m * res_tr["Pr"]
    w = M.window_quantities(cfg, cap)
    over = np.where(free > cap)[0]
    win = catchup_window(pi_bf, cap)
    pk = int(res_bf["Ph"].argmax())
    after = np.where((np.arange(T + 1) > pk) & (np.abs(E_bf) < 1e-6))[0]
    L = np.cumsum(free)
    return dict(
        cap=cap, cap_over_peak=cap / free.max(),
        over_first=int(over.min()), over_last=int(over.max()),
        s_a=w["s_a"], pi_at_s_a=float(pi_bf[w["s_a"]]), sat_first=win[0], sat_last=win[1],
        n_sat=w["n_sat"], W=w["W"], H_min=w["H_min"],
        depart_from_free_day=int(np.where(np.abs(pi_bf - free) > 1e-6)[0].min()),
        coincide_again_from=int(np.where(np.abs(pi_bf - free) > 1e-6)[0].max() + 1),
        peak_ph=float(res_bf["Ph"].max()), peak_ph_day=pk,
        peak_ph_over_peak_prod=float(res_bf["Ph"].max() / free.max()),
        peak_ph_over_peak_mPr=float(res_bf["Ph"].max() / (m * res_bf["Pr"]).max()),
        peak_ph_share_total_req=float(res_bf["Ph"].max() / L[-1]),
        ph_at_sat_start=float(res_bf["Ph"][win[0]]),
        drawn_down_to_demand_day=int(after.min()) if len(after) else -1,
        bf_max_shortage=float(max(0, -E_bf.min())),
        trunc_peak_shortage=float(max(0, -E_tr.min())), trunc_unmet_dose_days=float(np.maximum(-E_tr, 0).sum()),
        total_prod_bf=float(pi_bf.sum()), total_req=float(L[-1]),
        identity_err=M.identity_error(cfg, res_bf, pi_bf, L))


def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    cfg = CFG
    free = M.requirement(cfg)
    res_free = M.simulate(cfg, free)
    E_free = res_free["Ph"] - m * res_free["Pr"]
    rows = []
    add = lambda name, val: rows.append([name, val])

    # ---- Section 5.1 ----
    add("5.1 I1/N peak value", f"{res_free['I'][:, 0].max()/N:.4f}")
    add("5.1 I1/N peak day", int(res_free["I"][:, 0].argmax()))
    add("5.1 S/N at day 60", f"{res_free['S'][-1]/N:.4f}")
    add("5.1 R/N at day 60", f"{res_free['R'][-1]/N:.4f}")
    add("5.1 peak m*Pr/(Nm)", f"{(m*res_free['Pr']).max()/NM:.5f}")
    add("5.1 peak m*Pr/(Nm) day", int((m * res_free["Pr"]).argmax()))
    add("5.1 peak m*Pr (units)", f"{(m*res_free['Pr']).max():.0f}")
    add("5.1 peak production (units/day)", f"{free.max():.0f}")
    add("5.1 peak production day", int(free.argmax()))
    add("5.1 max stockout deficit", f"{max(0.0, -E_free.min()):.2e}")
    add("5.1 max excess", f"{max(0.0, E_free.max()):.2e}")
    add("5.1 max |population conservation error|", f"{np.abs(res_free['popsum']-N).max():.2e}")
    add("5.1 total requirement over T=60 (units)", f"{free.sum():.0f}")
    add("5.1 share of full-epidemic requirement inside T=60", f"{M.covered_fraction(cfg, T=60):.4f}")

    # ---- Section 5.2 ----
    cases = {c: cap_case(free, c) for c in (75_000.0, 50_000.0)}
    for c, d in cases.items():
        for kx, v in d.items():
            add(f"5.2 cap={int(c)}: {kx}", f"{v:.6g}" if isinstance(v, float) else v)
    M.write_csv(os.path.join(TAB, "tab_baseline_summary.csv"), ["quantity", "value"], rows)
    M.write_csv(os.path.join(TAB, "config_baseline.csv"), ["config", "parameter", "value"],
                M.config_rows(cfg, "main"))

    # ---- Figures (75k case, as in the manuscript) ----
    pi_con = M.backward_fill(np.cumsum(free), cfg.pi_max)
    res_con = M.simulate(cfg, pi_con)
    people_figure(res_free, "People side", "people.pdf")
    drug_figure(res_free, free, free, "Unconstrained production: drug side", "unconstrained_drug.pdf")
    drug_figure(res_con, pi_con, free, "Capacity-constrained production: drug side",
                "constrained_drug.pdf", cap=cfg.pi_max)
    d = cases[75_000.0]
    print(f"unconstrained: peak pi = {free.max():,.0f}  max stockout = {max(0, -E_free.min()):.2e}")
    print(f"constrained  : catch-up days ({d['sat_first']}, {d['sat_last']})  peak Ph = {d['peak_ph']:,.0f} "
          f"(day {d['peak_ph_day']})  max stockout = {d['bf_max_shortage']:.2e}")
    print(f"saved figures and tables in ./{OUT}/")


if __name__ == "__main__":
    main()
