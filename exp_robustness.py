"""
exp_robustness.py -- Section 5.4: calibration error in beta, naive vs adaptive vs reactive.

Reproduces robust_*.pdf and Tables 7-11 (as CSV), plus
  * Table 9 (belief requirement) at the paper's horizon AND run to completion,
  * a horizon check (does each epidemic finish inside T?),
  * the numbers quoted in the text of Section 5.4.

Run:  python exp_robustness.py        (outputs to ./out/figures and ./out/tables)
"""
import os
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import model as M
from model import CFG_ROBUST as CFG, SCENARIOS, EPS, Y_SWEEP

OUT = os.environ.get("OUT", "out")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
T, NM, PI_MAX, S0 = CFG.T, CFG.NM, CFG.pi_max, CFG.s0
n_i, n_d, k, m, rho = CFG.n_i, CFG.n_d, CFG.k, CFG.m, CFG.rho
Y_DEFAULT = CFG.Y


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------
def evaluate_all():
    results = {}
    for regime, R0 in SCENARIOS:
        cfg = CFG.with_(R0=R0)
        beta = cfg.beta
        d = dict(regime=regime, R0=R0, beta=beta, cfg=cfg)
        d["oracle"] = M.run(cfg, M.PlanPolicy(cfg, beta), beta)
        d["reactive"] = M.run(cfg, M.Reactive(cfg), beta)
        d["naive"], d["adaptive"] = {}, {}
        for eps in EPS:
            d["naive"][eps] = M.run(cfg, M.PlanPolicy(cfg, beta * (1 + eps)), beta)
            d["adaptive"][eps] = M.run(cfg, M.PlanPolicy(cfg, beta * (1 + eps), Y=Y_DEFAULT), beta)
        results[R0] = d
    return results


def sanity_checks(results):
    lines = []
    for R0, d in results.items():
        cfg, beta = d["cfg"], d["beta"]
        or_ = d["oracle"]; mo = M.metrics(cfg, or_)
        L = M.cum_requirement(cfg, beta)
        feas = bool(np.all(L <= (np.arange(T) + 1) * PI_MAX + 1e-6))
        ident = M.identity_error(cfg, or_, or_["pi"], L)
        allrecs = [or_, d["reactive"]] + list(d["naive"].values()) + list(d["adaptive"].values())
        cons = max(np.abs(r["popsum"] - cfg.N).max() for r in allrecs)
        capok = max(r["pi"].max() for r in allrecs) <= PI_MAX + 1e-9
        ad0 = M.run(cfg, M.PlanPolicy(cfg, beta, Y=Y_DEFAULT), beta)
        same = np.abs(ad0["pi"] - or_["pi"]).max()
        id_all = max(M.identity_error(cfg, rr, rr["pi"], L) for rr in allrecs)
        assert id_all < 1e-6
        lines.append(f"R0={R0} (identity over all {len(allrecs)} runs: max err {id_all:.1e}): feasible@cap={feas}  oracle unmet={mo['unmet']*NM:.2e}  "
                     f"identity err={ident:.1e}  conservation err={cons:.1e}  cap respected={capok}  "
                     f"|adaptive(eps=0)-oracle| max={same:.1e}")
        assert feas and mo["unmet"] * NM < 1e-6 and ident < 1e-5 and cons < 1e-5 and capok and same < 1e-6
    return lines


def collect_metrics(res):
    allm = {}
    for R0, d in res.items():
        cfg = d["cfg"]
        mo = M.metrics(cfg, d["oracle"]); Jo = mo["J"]

        def tag(rec):
            mt = M.metrics(cfg, rec); mt["dJ"] = mt["J"] - Jo
            bad = np.where(np.maximum(-mt["E"], 0) > cfg.tol)[0]
            mt["last_stockout"] = int(bad.max()) if len(bad) else -1
            return mt
        allm[R0] = dict(oracle=tag(d["oracle"]), reactive=tag(d["reactive"]),
                        naive={e: tag(d["naive"][e]) for e in EPS},
                        adaptive={e: tag(d["adaptive"][e]) for e in EPS},
                        adaptive_beta={e: float(d["adaptive"][e]["beta_trace"][-1]) for e in EPS})
    return allm


def y_sweep(res):
    out = {}
    for R0, d in res.items():
        cfg, beta = d["cfg"], d["beta"]
        Jo = M.metrics(cfg, d["oracle"])["J"]
        for eps in (-0.20, 0.20):
            for Y in Y_SWEEP:
                rec = M.run(cfg, M.PlanPolicy(cfg, beta * (1 + eps), Y=Y), beta)
                mt = M.metrics(cfg, rec); mt["dJ"] = mt["J"] - Jo
                out[(R0, eps, Y)] = mt
    return out


def first_correction_day(Y):
    t = n_i
    while t % Y != 0:
        t += 1
    return t


# ----------------------------------------------------------------------------
# Tables (CSV)
# ----------------------------------------------------------------------------
COLS = ["unmet", "peak_short", "stockout_days", "first_stockout", "mean_delay", "unserved_frac",
        "excess", "peak_excess", "final_net_inv", "prod_error", "J", "dJ", "fill_rate", "service_level",
        "prod_cv", "bullwhip", "peak_ph_frac_req", "total_prod"]


def table7(allm):
    rows = []
    for regime, R0 in SCENARIOS:
        cfg = CFG.with_(R0=R0)
        f = M.feasibility(cfg); w = M.window_quantities(cfg)
        rows.append([R0, regime, f"{f['beta']:.4f}", f"{f['peak_req']:.0f}", f["peak_day"],
                     f"{f['pi_feas']:.0f}", f"{f['cap_over_peak']:.2f}", f"{f['slack']:.3f}",
                     "" if w["s_a"] is None else w["s_a"], "" if w["u_star"] is None else w["u_star"]])
    M.write_csv(os.path.join(TAB, "tab7_scenarios.csv"),
                ["R0", "regime", "beta", "peak_requirement", "peak_day", "pi_feas", "pi_max_over_peak",
                 "slack_sigma", "s_a", "u_star"], rows)


def table8(allm):
    rows = []
    for regime, R0 in SCENARIOS:
        a = allm[R0]; mo = a["oracle"]
        rows.append([R0, "exact", "", f"{mo['excess']:.4f}", mo["stockout_days"], "0",
                     "", f"{mo['excess']:.4f}", mo["stockout_days"], "0"])
        for e in EPS:
            n, ad = a["naive"][e], a["adaptive"][e]
            rows.append([R0, int(round(100 * e)),
                         f"{n['unmet']:.4f}", f"{n['excess']:.4f}", n["stockout_days"], f"{n['dJ']:.4f}",
                         f"{ad['unmet']:.4f}", f"{ad['excess']:.4f}", ad["stockout_days"], f"{ad['dJ']:.4f}"])
    M.write_csv(os.path.join(TAB, "tab8_naive_adaptive.csv"),
                ["R0", "eps_percent", "naive_unmet", "naive_excess", "naive_SO_days", "naive_dJ",
                 "adaptive_unmet", "adaptive_excess", "adaptive_SO_days", "adaptive_dJ"], rows)


def belief_ratio(R0, eps, T_h=None):
    """Believed total requirement relative to the true requirement, over horizon T_h (None = to completion)."""
    cfg = CFG.with_(R0=R0)
    Tm = 6000 if T_h is None else T_h
    b_true, b_hat = cfg.beta, cfg.beta * (1 + eps)
    num = M.requirement(cfg, b_hat, Tm).sum()
    den = M.requirement(cfg, b_true, Tm).sum()
    return num / den


def table9():
    rows = []
    for _, R0 in SCENARIOS:
        cfg = CFG.with_(R0=R0)
        for e in (-0.20, -0.10, 0.10, 0.20):
            bh = cfg.beta * (1 + e)
            rows.append([R0, int(round(100 * e)), f"{R0 * (1 + e):.2f}",
                         f"{belief_ratio(R0, e, 120):.3f}",            # paper: horizon T = 120
                         f"{belief_ratio(R0, e, None):.3f}",           # run to completion
                         f"{M.covered_fraction(cfg, bh, 120):.3f}",    # share of the believed epidemic inside T=120
                         M.completion_day(cfg, bh)])
    M.write_csv(os.path.join(TAB, "tab9_belief_requirement.csv"),
                ["R0", "eps_percent", "R0_hat", "ratio_T120_paper", "ratio_to_completion",
                 "believed_epidemic_covered_by_T120", "believed_completion_day_99.9pct"], rows)


def table10(allm):
    rows = []
    for regime, R0 in SCENARIOS:
        a = allm[R0]; r = a["reactive"]
        ws = max((a["adaptive"][e] for e in EPS), key=lambda mt: mt["dJ"])
        so = f"{r['stockout_days']} ({r['first_stockout']}-{r['last_stockout']})"
        rows.append([R0, f"{r['unmet']:.4f}", f"{r['peak_short']:.4f}", so, f"{r['mean_delay']:.3f}",
                     f"{r['excess']:.4f}", f"{r['dJ']:.2f}",
                     f"{max(a['adaptive'][e]['unmet'] for e in EPS):.4f}",
                     f"{max(a['adaptive'][e]['dJ'] for e in EPS):.2f}",
                     f"{max(a['adaptive'][e]['mean_delay'] for e in EPS):.2f}"])
    M.write_csv(os.path.join(TAB, "tab10_reactive_vs_adaptive.csv"),
                ["R0", "reactive_unmet", "reactive_peak_short", "reactive_SO_days_first_last",
                 "reactive_delay_days_per_dose", "reactive_excess", "reactive_dJ",
                 "adaptive_worst_unmet", "adaptive_worst_dJ", "adaptive_worst_delay"], rows)


def table11(ysw):
    rows = []
    for _, R0 in SCENARIOS:
        for Y in Y_SWEEP:
            rows.append([R0, Y, first_correction_day(Y),
                         f"{ysw[(R0, -0.20, Y)]['unmet']:.4f}", f"{ysw[(R0, 0.20, Y)]['excess']:.4f}"])
    M.write_csv(os.path.join(TAB, "tab11_Y_sweep.csv"),
                ["R0", "Y", "first_correction_day", "unmet_eps_-20", "excess_eps_+20"], rows)


def full_tables(allm, ysw):
    rows = []
    for regime, R0 in SCENARIOS:
        a = allm[R0]; beta = R0 / n_i
        rows.append([R0, regime, "oracle", 0, f"{beta:.6f}", f"{beta:.6f}"] + [a["oracle"][c] for c in COLS])
        rows.append([R0, regime, "reactive", "", "", ""] + [a["reactive"][c] for c in COLS])
        for e in EPS:
            rows.append([R0, regime, "naive", int(round(100 * e)), f"{beta*(1+e):.6f}", f"{beta*(1+e):.6f}"]
                        + [a["naive"][e][c] for c in COLS])
            rows.append([R0, regime, "adaptive", int(round(100 * e)), f"{beta*(1+e):.6f}",
                         f"{a['adaptive_beta'][e]:.10f}"] + [a["adaptive"][e][c] for c in COLS])
    M.write_csv(os.path.join(TAB, "robustness_metrics_full.csv"),
                ["R0", "regime", "policy", "eps_percent", "beta_hat0", "beta_hat_final"] + COLS, rows)
    rows = [[R0, int(round(100 * e)), Y] + [mt[c] for c in COLS] for (R0, e, Y), mt in ysw.items()]
    M.write_csv(os.path.join(TAB, "robustness_Y_sweep_full.csv"), ["R0", "eps_percent", "Y"] + COLS, rows)


def horizon_check():
    """Does each epidemic finish inside the horizon? Slower epidemics (small R0) need longer T."""
    rows = []
    R0s = [1.04, 1.17, 1.2, 1.3, 1.5, 1.7, 1.9, 2.28]
    for R0 in R0s:
        cfg = CFG.with_(R0=R0)
        rows.append([R0, f"{cfg.beta:.4f}", M.completion_day(cfg, frac=0.99), M.completion_day(cfg, frac=0.999),
                     int(M.requirement(cfg, T=6000).argmax()),
                     f"{M.covered_fraction(cfg, T=60):.4f}", f"{M.covered_fraction(cfg, T=120):.4f}"])
    M.write_csv(os.path.join(TAB, "tab_horizon_check.csv"),
                ["R0", "beta", "day_99pct_of_requirement", "day_99.9pct_of_requirement", "peak_day",
                 "share_covered_T60", "share_covered_T120"], rows)


def text_claims(res, allm, info):
    """Numbers quoted in the prose of Section 5.4 -> CSV (name, value)."""
    rows = []
    add = lambda name, val: rows.append([name, val])
    for R0 in (1.3, 1.5, 1.7, 1.9):
        a = allm[R0]
        add(f"R0={R0}: naive eps=-20% first stockout day", a["naive"][-0.20]["first_stockout"])
    d15, a15 = res[1.5], allm[1.5]
    w = M.window_quantities(d15["cfg"])
    req = M.requirement(d15["cfg"])
    L = np.cumsum(req)
    add("R0=1.5 exact-plan s_a", w["s_a"]); add("R0=1.5 u*", w["u_star"])
    pr = d15["reactive"]["pi"]; hit = np.where(pr >= PI_MAX - 1e-6)[0]
    add("R0=1.5 reactive first ceiling day", int(hit.min())); add("R0=1.5 reactive ceiling days", len(hit))
    E = d15["reactive"]["Ph"] - m * d15["reactive"]["Pr"]
    add("R0=1.5 reactive min E/(Nm)", f"{E.min()/NM:.4f}"); add("R0=1.5 reactive min E day", int(E.argmin()))
    pe = d15["oracle"]["pi"]; sat = np.where(pe >= PI_MAX - 1e-6)[0]
    add("R0=1.5 exact-plan first ceiling day", int(sat.min()))
    for R0 in (1.5, 1.7, 1.9):
        d = res[R0]; wq = M.window_quantities(d["cfg"]); Er = d["reactive"]["Ph"] - m * d["reactive"]["Pr"]
        add(f"R0={R0}: reactive E bottoms on day", int(Er.argmin()))
        add(f"R0={R0}: u*+n_d+1", wq["u_star"] + n_d + 1)
        pr = d["reactive"]["pi"]; add(f"R0={R0}: reactive first ceiling day", int(np.where(pr >= PI_MAX - 1e-6)[0].min()))
    # naive R0=1.5 eps=-20% production peak lateness; +20% over-build ratio
    d = res[1.5]
    pk_true = int(req.argmax())
    pk_naive = int(d["naive"][-0.20]["pi"].argmax())
    add("R0=1.5 naive eps=-20% production peak day", pk_naive); add("R0=1.5 true requirement peak day", pk_true)
    add("R0=1.5 naive eps=-20% peak lateness (days)", pk_naive - pk_true)
    En = d["naive"][0.20]["Ph"] - m * d["naive"][0.20]["Pr"]
    Eo = d["oracle"]["Ph"] - m * d["oracle"]["Pr"]
    add("R0=1.5 naive eps=+20% peak net inv / planned peak (excess above s0)",
        f"{(En.max()-S0)/(Eo.max()-S0):.2f}")
    # R0=1.9 adaptive eps=-20%: production by day 5, exact plan by day 5
    d = res[1.9]
    pa, po = d["adaptive"][-0.20]["pi"], d["oracle"]["pi"]
    add("R0=1.9 adaptive(eps=-20%) cumulative production through day 4", f"{pa[:5].sum():.0f}")
    add("R0=1.9 exact plan cumulative production through day 4", f"{po[:5].sum():.0f}")
    add("R0=1.9 forgone production", f"{po[:5].sum()-pa[:5].sum():.0f}")
    add("R0=1.9 adaptive(eps=-20%) peak shortage (units)", f"{allm[1.9]['adaptive'][-0.20]['peak_short']*NM:.0f}")
    add("R0=1.9 exact s_a", M.window_quantities(d["cfg"])["s_a"])
    add("R0=1.9 cumulative production first 60 days adaptive(-20%) - exact",
        f"{pa[:60].sum()-po[:60].sum():.1f}")
    # excess figures R0=1.7
    add("R0=1.7 exact excess", f"{allm[1.7]['oracle']['excess']:.4f}")
    add("R0=1.7 adaptive +10% / +20% excess", f"{allm[1.7]['adaptive'][0.10]['excess']:.4f} / {allm[1.7]['adaptive'][0.20]['excess']:.4f}")
    add("R0=1.7 peak excess exact / adaptive+20%", f"{allm[1.7]['oracle']['peak_excess']:.5f} / {allm[1.7]['adaptive'][0.20]['peak_excess']:.5f}")
    # adaptive beta recovery
    err = max(abs(allm[R0]["adaptive_beta"][e] - R0 / n_i) for R0 in allm for e in EPS)
    add("max |beta_hat_final - beta| over 16 adaptive runs", f"{err:.2e}")
    nosh = sum(1 for R0 in allm for e in EPS if allm[R0]["adaptive"][e]["stockout_days"] == 0)
    add("adaptive runs with zero stockout days (of 16)", nosh)
    # reactive vs adaptive ratios R0=1.9
    r19, a19 = allm[1.9]["reactive"], max((allm[1.9]["adaptive"][e] for e in EPS), key=lambda mt: mt["unmet"])
    add("R0=1.9 reactive unmet / adaptive worst unmet", f"{r19['unmet']/a19['unmet']:.1f}")
    add("R0=1.9 reactive mean delay", f"{r19['mean_delay']:.2f}")
    add("R0=1.9 adaptive worst mean delay", f"{a19['mean_delay']:.2f}")
    add("R0=1.9 adaptive worst dJ", f"{max(allm[1.9]['adaptive'][e]['dJ'] for e in EPS):.2f}")
    # deadline rule for eps=-20%
    for R0 in (1.5, 1.7, 1.9):
        mt = allm[R0]["naive"][-0.20]
        wq = M.window_quantities(res[R0]["cfg"])
        s_a = wq["s_a"]; dso = mt["first_stockout"]
        add(f"R0={R0} eps=-20%: d_so (naive) / s_a / t*=min(s_a, d_so-(n_d+1))", f"{dso} / {s_a} / {min(s_a, dso-(n_d+1))}")
    M.write_csv(os.path.join(TAB, "text_claims_sec54.csv"), ["quantity", "value"], rows)


# ----------------------------------------------------------------------------
# Plot style and helpers (unchanged from the original script)
# ----------------------------------------------------------------------------
COL = dict(reactive="#7570b3", naive="#d95f02", adaptive="#1b9e77", oracle="#000000")
LAB = dict(reactive="Reactive (order-up-to)", naive="Naive (fixed $\\hat\\beta_0$)",
           adaptive="Adaptive (re-estimated $\\hat\\beta$)", oracle="Exact-$\\beta$ plan")
BAR_COL = dict(COL, oracle="#a6a6a6")


def set_style():
    mpl.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.7,
        "pdf.fonttype": 42, "savefig.dpi": 300})


def symlog_axis(ax, linthresh, top, bottom=0.0):
    ax.set_yscale("symlog", linthresh=linthresh, linscale=0.45)
    ax.set_ylim(bottom, top)
    e0 = int(np.floor(np.log10(linthresh))); e1 = int(np.ceil(np.log10(top)))
    ticks = [0.0] + [10.0 ** e for e in range(e0, e1 + 1) if 10.0 ** e <= top]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}"))
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())


SCENARIOS_MAP = [(R0, regime) for regime, R0 in SCENARIOS]


def col_title(R0, info):
    regime = dict(SCENARIOS_MAP)[R0]
    return f"$R_0={R0}$ ({regime})\ncap slack {info[R0]['slack']:.2f}"


def fig_robustness(allm, info, fname):
    eps_all = [-0.20, -0.10, 0.0, 0.10, 0.20]
    rows = [("unmet", "Unmet demand\n(dose-days $/\\,Nm$)", ("sym", 0.001, 20.0)),
            ("excess", "Excess above safety stock\n(dose-days $/\\,Nm$)", ("sym", 0.001, 20.0)),
            ("stockout_days", "Stockout days\n(of %d)" % T, ("lin", 0, T + 8))]
    fig, axes = plt.subplots(3, 4, figsize=(7.6, 7.5), sharex=True, sharey="row")
    for j, (regime, R0) in enumerate(SCENARIOS):
        a = allm[R0]
        for i, (key, ylabel, (mode, lt, top)) in enumerate(rows):
            ax = axes[i, j]
            for pol in ("naive", "adaptive"):
                ys = [a["oracle"][key] if e == 0.0 else a[pol][e][key] for e in eps_all]
                ax.plot([100 * e for e in eps_all], ys, marker="o" if pol == "naive" else "s",
                        ms=4.5, color=COL[pol], label=LAB[pol], zorder=3 if pol == "adaptive" else 2)
            ax.plot([0], [a["oracle"][key]], marker="D", ms=6, color="black", ls="none", zorder=4,
                    label="Exact-$\\beta$ plan ($\\varepsilon=0$)")
            ax.axvline(0, color="0.6", lw=0.8, ls=":")
            if mode == "sym":
                symlog_axis(ax, lt, top)
            else:
                ax.set_ylim(0, top)
            if i == 0:
                ax.set_title(col_title(R0, info), fontsize=8.5)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 2:
                ax.set_xlabel("$\\hat\\beta_0$ error $\\varepsilon$ (%)")
                ax.set_xticks([-20, -10, 0, 10, 20])
                ax.set_xticklabels(["\u221220", "\u221210", "0", "+10", "+20"])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.075, top=0.865, hspace=0.20, wspace=0.12)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_vs_reactive(allm, info, fname):
    panels = [("unmet", "(a) Unmet demand (dose-days $/\\,Nm$)", 0.001, 30.0),
              ("excess", "(b) Excess above safety stock (dose-days $/\\,Nm$)", 0.001, 30.0),
              ("dJ", "(c) Cost relative to the exact-$\\beta$ plan, $\\Delta J/(Nm)$", 0.01, 3000.0)]
    pols = ["reactive", "naive", "adaptive", "oracle"]
    w = 0.19; offs = np.array([-1.5, -0.5, 0.5, 1.5]) * w
    x = np.arange(len(SCENARIOS))
    fig, axes = plt.subplots(3, 1, figsize=(6.8, 8.9), sharex=True)
    for ax, (key, title, lt, top) in zip(axes, panels):
        for p, off in zip(pols, offs):
            worst, best = [], []
            for _, R0 in SCENARIOS:
                a = allm[R0]
                v = [a[p][key]] if p in ("reactive", "oracle") else [a[p][e][key] for e in EPS]
                worst.append(max(v)); best.append(min(v))
            ax.bar(x + off, worst, w, color=BAR_COL[p], edgecolor="black", linewidth=0.5, zorder=3)
            if p in ("naive", "adaptive"):
                ax.plot(x + off, best, ls="none", marker="_", ms=15, mew=1.8, color="black", zorder=5)
        symlog_axis(ax, lt, top, bottom=0.0 if key != "dJ" else -lt)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel("")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"$R_0={R0}$\n{reg}\ncap slack {info[R0]['slack']:.2f}" for reg, R0 in SCENARIOS])
    handles = [Patch(facecolor=BAR_COL[p], edgecolor="black", linewidth=0.5, label=LAB[p]) for p in pols]
    handles.append(Line2D([0], [0], ls="none", marker="_", ms=15, mew=1.8, color="black",
                          label="best case over $\\varepsilon$ (bars: worst case)"))
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.997))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.095, top=0.865, hspace=0.30)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_traj(res, info, R0, fname, eps_list=(-0.20, 0.20)):
    d = res[R0]; cfg = d["cfg"]; beta = d["beta"]
    t, t1 = np.arange(T), np.arange(T + 1)
    req = M.requirement(cfg, beta)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.8), sharex=True, sharey="row")
    for j, eps in enumerate(eps_list):
        axp, axe = axes[0, j], axes[1, j]
        axp.plot(t, req / NM, color="0.55", ls=":", lw=1.6, zorder=1)
        axp.axhline(PI_MAX / NM, color="#d62728", ls="--", lw=1.0, zorder=1)
        series = [("reactive", d["reactive"]), ("naive", d["naive"][eps]),
                  ("adaptive", d["adaptive"][eps]), ("oracle", d["oracle"])]
        for p, rec in series:
            ls = "--" if p == "oracle" else "-"
            lw = 1.4 if p == "oracle" else 1.8
            z = {"reactive": 2, "naive": 3, "adaptive": 4, "oracle": 5}[p]
            axp.plot(t, rec["pi"] / NM, color=COL[p], ls=ls, lw=lw, zorder=z)
            E = rec["Ph"] - m * rec["Pr"]
            axe.plot(t1, E / NM, color=COL[p], ls=ls, lw=lw, zorder=z)
        axe.axhline(0, color="black", lw=0.9, zorder=1)
        axe.axhline(S0 / NM, color="0.45", ls=":", lw=1.0, zorder=1)
        bh = beta * (1 + eps)
        axp.set_title(f"$\\varepsilon={100*eps:+.0f}\\%$:  $\\hat\\beta_0={bh:.3f}$  "
                      f"($\\hat R_0={bh*n_i:.2f}$ vs true ${beta*n_i:.1f}$)".replace("-", "\u2212"), fontsize=8.8)
        axe.set_xlabel("Day"); axe.set_xlim(0, T)
    axes[0, 0].set_ylabel("Production $\\pi_t/(Nm)$")
    axes[1, 0].set_ylabel("Net inventory $E_t/(Nm)$")
    handles = [Line2D([0], [0], color=COL[p], ls="--" if p == "oracle" else "-", label=LAB[p]) for p in
               ("reactive", "naive", "adaptive", "oracle")]
    handles += [Line2D([0], [0], color="0.55", ls=":", label="true requirement $\\rho m I_k/(Nm)$"),
                Line2D([0], [0], color="#d62728", ls="--", lw=1, label="$\\pi_{\\max}/(Nm)$"),
                Line2D([0], [0], color="0.45", ls=":", lw=1, label="safety stock $s_0/(Nm)$ (in $E_t/(Nm)$)")]
    fig.suptitle(f"Trajectories, $R_0={R0}$, $\\pi_{{\\max}}={PI_MAX:,.0f}$  (cap slack {info[R0]['slack']:.2f})",
                 fontsize=10, fontweight="bold", y=0.985)
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.945))
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.08, top=0.80, hspace=0.16, wspace=0.08)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_Y(ysw, info, fname):
    rows = [("unmet", "Unmet demand\n(dose-days $/\\,Nm$)"),
            ("excess", "Excess above safety stock\n(dose-days $/\\,Nm$)")]
    xs = np.arange(len(Y_SWEEP))
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 5.4), sharex=True, sharey="row")
    tops = {}
    for key, _ in rows:
        tops[key] = 1.15 * max(ysw[(R0, e, Y)][key] for _, R0 in SCENARIOS for e in (-0.2, 0.2) for Y in Y_SWEEP)
    for j, (regime, R0) in enumerate(SCENARIOS):
        for i, (key, ylabel) in enumerate(rows):
            ax = axes[i, j]
            for eps, mk, ls in ((-0.20, "o", "-"), (0.20, "s", "--")):
                ax.plot(xs, [ysw[(R0, eps, Y)][key] for Y in Y_SWEEP], marker=mk, ls=ls, ms=4.5,
                        color=COL["adaptive"], label=f"$\\varepsilon={100*eps:+.0f}\\%$".replace("-", "\u2212"))
            ax.axvline(Y_SWEEP.index(Y_DEFAULT), color="0.6", ls=":", lw=0.9)
            ax.set_ylim(0, tops[key])
            if key == "unmet" and max(ysw[(R0, e, Y)][key] for e in (-0.2, 0.2) for Y in Y_SWEEP) == 0.0:
                ax.text(0.5, 0.5, "no shortage for any $Y$", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8.5, color="0.35")
            if i == 0:
                ax.set_title(col_title(R0, info), fontsize=8.5)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("$Y$ (days)")
                ax.set_xticks(xs); ax.set_xticklabels([str(y) for y in Y_SWEEP])
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(Line2D([0], [0], color="0.6", ls=":", lw=0.9)); l.append(f"default $Y={Y_DEFAULT}$")
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.105, top=0.855, hspace=0.20, wspace=0.12)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    set_style()
    res = evaluate_all()
    checks = sanity_checks(res)
    print("\n".join(checks))
    info = {R0: M.feasibility(CFG.with_(R0=R0)) for _, R0 in SCENARIOS}
    allm = collect_metrics(res)
    ysw = y_sweep(res)
    table7(allm); table8(allm); table9(); table10(allm); table11(ysw)
    full_tables(allm, ysw); horizon_check(); text_claims(res, allm, info)
    M.write_csv(os.path.join(TAB, "config_robustness.csv"), ["config", "parameter", "value"],
                M.config_rows(CFG, "robustness"))
    with open(os.path.join(TAB, "robustness_sanity.txt"), "w") as f:
        f.write("\n".join(checks) + "\n")
    fig_robustness(allm, info, "robust_naive_vs_adaptive.pdf")
    fig_vs_reactive(allm, info, "robust_vs_reactive.pdf")
    fig_traj(res, info, 1.5, "robust_trajectories_R0_1.5.pdf")
    fig_traj(res, info, 1.9, "robust_trajectories_R0_1.9.pdf")
    fig_Y(ysw, info, "robust_Y_sensitivity.pdf")
    print(f"saved figures and tables in ./{OUT}/")


if __name__ == "__main__":
    main()
