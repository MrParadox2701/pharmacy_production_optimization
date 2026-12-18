"""
exp_delay.py -- E3-lite (R2.1, R2.2): what does a dispersed infection-to-diagnosis delay do to the feedforward rule?

Truth: the 3-stage infectious chain (transmission, beta = R0/3) is unchanged; presenting patients on day u are
        P_u = sum_d w_d F_{u-d},   F_t = new infections computed in step t (F_{-1} = initial seed),
with a delay pmf w (infection -> diagnosis, in the model's day convention; the paper's baseline is w_3 = 1 = n_i).
The drug side is the paper's plant (queue Pr, delivery pipeline of n_d stages, hard min), deterministic and noise-free,
no ceiling: this isolates the delay assumption.  (Noise, reporting and new baselines are E3 proper, on hold.)

Rules for day s (a decision released on day s reaches the pharmacy state at s + n_d + 1):
  fixed (mean-matched)   : pi_s = rho m F_{s + n_d - round(E[d])}                 (the paper's rule with k = round(E[d]) - n_d)
  delay-aware, stage-1   : pi_s = rho m sum_d w_d F_{min(s + n_d - d, s-1)}        (only information in I_1 and older: k >= 1 regime)
  delay-aware, real-time : pi_s = rho m sum_d w_d F_{min(s + n_d - d, s)}          (needs a real-time infection signal)

Literature delay (care-seeking, adults with ILI who sought care; Biggerstaff et al., J Infect Dis 2014, Table 4):
  within 2 days of onset 34.6%, 3-7 days 47.4%, >7 days 18.0%.   ASSUMPTIONS (ours): uniform within bins on days
  {0,1,2}, {3..7}, {8..14}; incubation fixed at 2 days (reported average 2, range 1-4; Carrat et al. 2008);
  delay to diagnosis d = 2 + onset-to-care.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

import model as M
from model import CFG_MAIN

OUT = os.environ.get("OUT", "out")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
CFG = CFG_MAIN.with_(T=100)
N_I, N_D, RHO, MM, NM = CFG.n_i, CFG.n_d, CFG.rho, CFG.m, CFG.NM
INCUBATION = 2
BINS = [(34.6, [0, 1, 2]), (47.4, [3, 4, 5, 6, 7]), (18.0, list(range(8, 15)))]


def literature_pmf():
    w = {}
    for pct, days in BINS:
        for c in days:
            w[INCUBATION + c] = w.get(INCUBATION + c, 0.0) + pct / 100.0 / len(days)
    z = sum(w.values())
    return {d: v / z for d, v in w.items()}


VARIANTS = {
    "fixed (paper)": {3: 1.0},
    "narrow (mean 3)": {2: 0.25, 3: 0.50, 4: 0.25},
    "literature": literature_pmf(),
}


def inflow(cfg):
    """F[j] for j = -1..T+2 stored with offset 1:  F(-1) = seed, F(t) = I_{1,t+1}."""
    I = M.epidemic_I(cfg, T=cfg.T + 3)
    F = np.concatenate([[cfg.seed], I[1 : cfg.T + 4, 0]])
    return lambda j: 0.0 if j < -1 else float(F[j + 1])


def presenters(F, w, T):
    return np.array([sum(wt * F(u - d) for d, wt in w.items()) for u in range(T)])


def drug_run(cfg, pi, P):
    """Paper's drug side with arbitrary presenting patients P_u entering the queue Pr_{u+1}."""
    Pr, Ph, pipe = 0.0, cfg.s0, np.zeros(cfg.n_d)
    E, Phs, Prs = [Ph - cfg.m * Pr], [Ph], [Pr]
    for t in range(cfg.T):
        treat = min(Pr, Ph / cfg.m)
        Pr_n = Pr + cfg.rho * P[t] - treat
        Ph_n = Ph + pipe[-1] - min(cfg.m * Pr, Ph)
        pipe = np.concatenate([[pi[t]], pipe[:-1]])
        Pr, Ph = Pr_n, Ph_n
        E.append(Ph - cfg.m * Pr); Phs.append(Ph); Prs.append(Pr)
    return np.array(E), np.array(Phs), np.array(Prs)


def rule_fixed(cfg, F, dbar):
    return np.array([cfg.rho * cfg.m * F(s + cfg.n_d - dbar) for s in range(cfg.T)])


def rule_aware(cfg, F, w, last):
    return np.array([cfg.rho * cfg.m * sum(wt * F(min(s + cfg.n_d - d, s + last)) for d, wt in w.items()) for s in range(cfg.T)])


def summarise(E, peak_req):
    Em = np.maximum(-E, 0.0); Ep = np.maximum(E, 0.0)
    return dict(unmet=Em[:-1].sum() / NM, peak_short_pct=100 * Em.max() / peak_req, excess=Ep[:-1].sum() / NM)


def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    F = inflow(CFG)
    peak_req = RHO * MM * M.epidemic_I(CFG, T=CFG.T)[:, 0].max()
    # sanity: fixed delay 3 and the paper's rule must be exact (and equal to the plant in model.py)
    P0 = presenters(F, {3: 1.0}, CFG.T)
    E0, _, _ = drug_run(CFG, rule_fixed(CFG, F, 3), P0)
    assert np.abs(E0).max() < 1e-6, np.abs(E0).max()
    pi_ref = M.requirement(CFG)
    assert np.abs(rule_fixed(CFG, F, 3) - pi_ref).max() < 1e-9

    rows, curves = [], {}
    for name, w in VARIANTS.items():
        P = presenters(F, w, CFG.T)
        dbar = int(round(sum(d * wt for d, wt in w.items())))
        share_early = sum(wt for d, wt in w.items() if d < N_D + 1)         # earlier than the stage-1 trigger allows
        share_early_rt = sum(wt for d, wt in w.items() if d < N_D)          # earlier than even F_s allows
        pols = {"fixed rule (mean-matched)": rule_fixed(CFG, F, dbar),
                "delay-aware, stage-1 trigger": rule_aware(CFG, F, w, -1),
                "delay-aware, real-time infection signal": rule_aware(CFG, F, w, 0)}
        for pn, pi in pols.items():
            E, Ph, Pr = drug_run(CFG, pi, P)
            sm = summarise(E, peak_req)
            rows.append([name, f"{sum(d*wt for d,wt in w.items()):.2f}", dbar, pn, f"{sm['unmet']:.5f}",
                         f"{sm['peak_short_pct']:.2f}", f"{sm['excess']:.5f}", f"{100*share_early:.1f}", f"{100*share_early_rt:.1f}"])
            curves[(name, pn)] = (E, P)
            print(f"{name:16s} {pn:42s} unmet={sm['unmet']:.5f} peak short={sm['peak_short_pct']:.2f}% excess={sm['excess']:.5f}", flush=True)
    M.write_csv(os.path.join(TAB, "tab_delay_dispersion.csv"),
                ["delay_variant", "mean_delay_days", "rounded_mean_used_by_fixed_rule", "rule", "unmet_dose_days_over_Nm",
                 "peak_shortage_pct_of_peak_requirement", "excess_dose_days_over_Nm", "pct_demand_earlier_than_stage1_trigger",
                 "pct_demand_earlier_than_real_time_trigger"], rows)
    lit = VARIANTS["literature"]
    M.write_csv(os.path.join(TAB, "tab_delay_pmf_literature.csv"), ["delay_days_infection_to_diagnosis", "probability", "cumulative"],
                [[d, f"{lit[d]:.5f}", f"{sum(v for k, v in lit.items() if k <= d):.5f}"] for d in sorted(lit)])
    M.write_csv(os.path.join(TAB, "config_delay.csv"), ["parameter", "value"],
                [["source", "Biggerstaff et al., J Infect Dis 210(4):535-544 (2014), Table 4: <=2 d 34.6%, 3-7 d 47.4%, >7 d 18.0%"],
                 ["assumption: within-bin allocation", "uniform on onset-to-care days {0,1,2}, {3..7}, {8..14}"],
                 ["assumption: incubation", "fixed 2 days (average 2, range 1-4; Carrat et al., Am J Epidemiol 2008)"],
                 ["assumption: transmission chain", "3 infectious stages, beta = R0/3, R0 = 1.5 (unchanged)"], ["T", CFG.T]])

    # ---- figure ----
    cols = {"fixed (paper)": "#000000", "narrow (mean 3)": "#1b9e77", "literature": "#d95f02"}
    fig, ax = plt.subplots(2, 2, figsize=(7.6, 6.4), constrained_layout=True)
    a = ax[0, 0]
    dd = np.arange(0, 18)
    for name, w in VARIANTS.items():
        cdf = [sum(v for d_, v in w.items() if d_ <= d) for d in dd]
        a.step(dd, cdf, where="post", color=cols[name], lw=1.8, label=name)
    a.axvline(N_D + 1, color="#d62728", ls="--", lw=1.0, label=r"$n_d+1$")
    a.set_xlabel("delay infection $\\to$ diagnosis $d$ (days)"); a.set_ylabel("cumulative share of patients"); a.set_xlim(0, 17)
    a.set_title("(a) delay distributions (CDF)")
    a.legend(frameon=False, fontsize=7.5, loc=(0.55,0.45)); a.grid(alpha=0.25)
    a = ax[0, 1]
    tt = np.arange(CFG.T)
    for name in VARIANTS:
        P = curves[(name, "fixed rule (mean-matched)")][1]
        a.plot(tt, RHO * MM * P / NM, color=cols[name], lw=1.7, label=name)
    a.set_xlabel("day"); a.set_ylabel(r"dose demand $\rho m P_u/(Nm)$"); a.set_title("(b) resulting demand"); a.grid(alpha=0.25)
    a.set_xlim(0, 90)
    for k_, (pn, ttl) in enumerate((("fixed rule (mean-matched)", "(c) fixed (mean-matched) rule: net inventory"),
                                    ("delay-aware, stage-1 trigger", "(d) delay-aware rule (stage-1 trigger): net inventory"))):
        a = ax[1, k_]
        for name in VARIANTS:
            E = curves[(name, pn)][0]
            a.plot(np.arange(CFG.T + 1), E / NM, color=cols[name], lw=1.6, label=name)
        if k_ == 1:
            E = curves[("literature", "delay-aware, real-time infection signal")][0]
            a.plot(np.arange(CFG.T + 1), E / NM, color="#00DDFF", lw=1.3, ls="--", label=" real-time signal")
        a.axhline(0, color="k", lw=0.8); a.set_xlabel("day"); a.set_ylabel(r"$E_t/(Nm)$"); a.set_title(ttl, fontsize=8.5)
        a.grid(alpha=0.25); a.set_xlim(0, 90)
        if k_ == 1:
            a.legend(frameon=False, fontsize=7,loc = "lower right")
    fig.savefig(os.path.join(FIG, "delay_dispersion.pdf")); plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
