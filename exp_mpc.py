"""
exp_mpc.py -- Section 5.3: receding-horizon MPC versus backward-fill; minimum-horizon formula.

MPC is given ONLY the dynamics (softmin inside the optimiser, hard-min plant), the current state,
the bounds and the cost J = sum_t [c_s E^- + c_h E^+] + c_T E^-(T); zero initial guess.

Thresholds (the manuscript's definitions):
  H0  : smallest H with cumulative unmet demand <= TOL dose-days for it and every larger tested H
  H*  : smallest H with J within TOL of its minimum over the tested horizons (cost-minimising horizon)
  Hmin: |W| + n_d   (predicted from backward-fill, no optimisation)

Run:  python exp_mpc.py            (full: 6 ceilings, ~ tens of minutes on one core)
      python exp_mpc.py --quick    (75k ceiling only)
"""
import os
import sys
import time
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.cm import plasma

import model as M
from model import CFG_MAIN as CFG, CAPS_VAL

OUT = os.environ.get("OUT", "out")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
T, m, n_i, n_d, NM = CFG.T, CFG.m, CFG.n_i, CFG.n_d, CFG.NM
DRUG_LABEL = r"Drug units $/\,(Nm)$"
PI_MAX = CFG.pi_max
H_START, H_EXTRA = 10, 3
KAPPA = 2000.0          # softmin sharpness (optimiser only)
SC = 1e5                # internal solver scaling only
TOL = 1.0               # "solved" = unmet demand <= 1 dose-day
DELTA = 1e-3            # |E| smoothing (scaled units; = 100 doses)


# ----------------------------------------------------------------------------
# MPC
# ----------------------------------------------------------------------------
_solvers = {}


def state_vec(x):
    return np.concatenate([[x["S"]], x["I"], [x["Pr"]], x["pipe"], [x["Ph"]]]) / SC


def get_solver(cfg, H, delta):
    key = (H, delta, cfg.n_i, cfg.n_d, round(cfg.beta, 12), cfg.rho, cfg.m, cfg.N, cfg.c_s, cfg.c_h, cfg.c_T)
    if key in _solvers:
        return _solvers[key]
    ni, npp = cfg.n_i, cfg.n_d

    def smin(a, b):
        return -ca.logsumexp(ca.vertcat(-KAPPA * a, -KAPPA * b)) / KAPPA

    sabs = lambda e: ca.sqrt(e * e + delta * delta)
    u = ca.SX.sym("u", H)
    p = ca.SX.sym("p", ni + npp + 3)
    S = p[0]
    I = [p[1 + j] for j in range(ni)]
    Pr = p[1 + ni]
    pipe = [p[2 + ni + j] for j in range(npp)]
    Ph = p[2 + ni + npp]
    Nn = cfg.N / SC
    J = 0
    for j in range(H):
        E = Ph - cfg.m * Pr
        J += cfg.c_s * 0.5 * (-E + sabs(E)) + cfg.c_h * 0.5 * (E + sabs(E))
        new_inf = cfg.beta * S * sum(I) / Nn
        tr = smin(Pr, Ph / cfg.m)
        Pr, Ph = Pr + cfg.rho * I[-1] - tr, Ph + pipe[-1] - cfg.m * tr
        S, I = S - new_inf, [new_inf] + I[:-1]
        pipe = [u[j]] + pipe[:-1]
    E = Ph - cfg.m * Pr
    J += cfg.c_T * 0.5 * (-E + sabs(E)) + 1e-9 * ca.sumsqr(u)
    s = ca.nlpsol("mpc", "ipopt", {"x": u, "p": p, "f": J},
                  {"ipopt.print_level": 0, "print_time": 0, "ipopt.tol": 1e-9, "ipopt.max_iter": 500})
    _solvers[key] = s
    return s


def run_mpc(cfg, H, cap, delta=None):
    delta = DELTA if delta is None else delta
    solver = get_solver(cfg, H, delta)
    x = M.init_state(cfg)
    guess, pi = np.zeros(H), np.zeros(cfg.T)
    for t in range(cfg.T):
        sol = solver(x0=guess / SC, p=state_vec(x), lbx=np.zeros(H), ubx=np.full(H, cap / SC))
        u_seq = np.array(sol["x"]).flatten() * SC
        pi[t] = u_seq[0]
        guess = np.concatenate([u_seq[1:], u_seq[-1:]])
        x = M.step(x, pi[t], cfg)
    return pi


def evaluate(cfg, pi):
    res = M.simulate(cfg, pi)
    mt = M.metrics(cfg, res, pi)
    return dict(J=mt["J_raw"], short=mt["short_all"], excess=mt["excess_all"],
                peak_short=mt["peak_short_raw"], res=res, pi=pi)


def sweep(cfg, cap, Hs, delta=None):
    c = cfg.with_(pi_max=cap)
    out = {}
    for H in Hs:
        out[H] = evaluate(c, run_mpc(c, H, cap, delta))
    return out


def first_solving(sw, Hs):
    """H0: smallest H such that every tested H' >= H has cumulative shortage <= TOL."""
    ok = [sw[H]["short"] <= TOL for H in Hs]
    for i, H in enumerate(Hs):
        if all(ok[i:]):
            return H
    return None


def cost_minimising(sw, Hs):
    """H*: smallest H with J within TOL of the minimum over the tested horizons."""
    Jmin = min(sw[H]["J"] for H in Hs)
    for H in Hs:
        if sw[H]["J"] <= Jmin + TOL:
            return H, Jmin
    return None, Jmin


def verify_identities(cfg, cap):
    c = cfg.with_(pi_max=cap)
    w = M.window_quantities(c, cap)
    res = M.simulate(c, w["pi"])
    E = res["Ph"] - m * res["Pr"]
    lag = n_d + 1
    e1 = max(abs(E[t] - (w["C"][t - lag] - w["L"][t - lag])) for t in range(lag, T))
    e2 = abs(res["Ph"].max() - (cap + (w["C"] - w["L"]).max()))
    return e1, e2


# ----------------------------------------------------------------------------
# Figures (unchanged from the original script apart from normalisation constants)
# ----------------------------------------------------------------------------
def fig_sweep(Hs, sw, J_bf, H_star, H_pred, fname):
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(6.4, 8.0), sharex=True, constrained_layout=True)
    short = np.array([sw[H]["short"] for H in Hs]) / NM
    exc = np.array([sw[H]["excess"] for H in Hs]) / NM
    ratio = np.array([sw[H]["J"] for H in Hs]) / J_bf
    pk = np.array([sw[H]["peak_short"] for H in Hs]) / NM
    for a in (a1, a2, a3):
        a.axvspan(Hs[0] - 0.5, H_star - 0.5, color="#f4cccc", alpha=0.45, lw=0)
        a.axvline(H_pred, color="#444444", ls="--", lw=1.1)
    a1.plot(Hs, short, "o-", color="#d62728", ms=4.5, label=r"$\sum E^-/(Nm)$  unmet demand")
    a1.plot(Hs, exc, "s-", color="#1f77b4", ms=4, label=r"$\sum E^+/(Nm)$  excess stock")
    a1.set_ylabel(r"Dose-days $/\,(Nm)$"); a1.set_title("(a) Cumulative unmet demand and excess inventory")
    a1.set_ylim(0, max(short.max(), exc.max()) * 1.55); a1.legend(loc="upper left", frameon=False)
    a2.plot(Hs, pk, "o-", color="#9467bd", ms=4.5, label=r"$\max_t E^-_t/(Nm)$  peak shortage")
    a2.set_ylabel(DRUG_LABEL); a2.set_title("(b) Peak shortage")
    a2.set_ylim(0, pk.max() * 1.55 + 1e-9); a2.legend(loc="upper left", frameon=False)
    a2.text(0.60, 0.93, "insufficient horizon\n(shaded)", transform=a2.transAxes, color="#a61c1c",
            fontsize=8.5, va="top", ha="center")
    a2.text(0.985, 0.93, rf"$H_{{\min}}=|\mathcal{{W}}|+n_d={H_pred}$" "\n(dashed line)",
            transform=a2.transAxes, fontsize=8.5, va="top", ha="right")
    a3.semilogy(Hs, ratio, "o-", color="black", ms=4.5, label=r"$J_{\mathrm{MPC}}/J_{\mathrm{BF}}$")
    a3.axhline(1.0, color="#2ca02c", lw=1.2, label="backward-fill (= 1)")
    a3.set_ylabel("Cost ratio (log scale)"); a3.set_xlabel("MPC prediction horizon $H$ (days)")
    a3.set_title("(c) Cost relative to backward-fill"); a3.set_xticks(Hs)
    a3.set_xlim(Hs[0] - 0.7, Hs[-1] + 0.7); a3.set_ylim(0.7, ratio.max() * 3)
    a3.legend(loc="upper right", frameon=False)
    fig.suptitle(rf"MPC horizon sweep, $\pi_{{\max}}={PI_MAX:,.0f}$", fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_traj(Hs_sel, sw, w, cap, fname):
    tp, t = np.arange(T), np.arange(T + 1)
    cols = plasma(np.linspace(0.0, 0.8, len(Hs_sel)))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 6.6), sharex=True, constrained_layout=True)
    a1.plot(tp, w["free"] / NM, color="#7f7f7f", ls=":", lw=1.5, label=r"unconstrained requirement")
    a1.axhline(cap / NM, color="#7f7f7f", lw=1.0, ls="--")
    for c, H in zip(cols, Hs_sel):
        a1.plot(tp, sw[H]["pi"] / NM, color=c, lw=1.7, label=f"MPC $H={H}$")
    a1.plot(tp, w["pi"] / NM, color="black", lw=2.2, ls=(0, (5, 2)), label="backward-fill")
    a1.set_ylabel(DRUG_LABEL); a1.set_title(r"(a) Production $\pi(t)/(Nm)$")
    a1.set_ylim(0, a1.get_ylim()[1] * 1.60); a1.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    res_bf = M.simulate(CFG.with_(pi_max=cap), w["pi"])
    a2.plot(t, m * res_bf["Pr"] / NM, color="#7f7f7f", ls=":", lw=1.5, label=r"demand $m\,Pr/(Nm)$")
    for c, H in zip(cols, Hs_sel):
        a2.plot(t, sw[H]["res"]["Ph"] / NM, color=c, lw=1.7)
    a2.plot(t, res_bf["Ph"] / NM, color="black", lw=2.2, ls=(0, (5, 2)), label="backward-fill")
    a2.set_ylabel(DRUG_LABEL); a2.set_xlabel("Day"); a2.set_xlim(0, T)
    a2.set_title(r"(b) Pharmacy stock $Ph(t)/(Nm)$"); a2.set_ylim(0, a2.get_ylim()[1] * 1.25)
    a2.legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle(rf"Effect of the horizon, $\pi_{{\max}}={cap:,.0f}$", fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_formula(w, cap, rows, fname):
    tp = np.arange(T)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 7.0), constrained_layout=True)
    a1.plot(tp, w["free"] / NM, color="#7f7f7f", ls=":", lw=1.6, label="unconstrained requirement")
    a1.plot(tp, w["pi"] / NM, color="black", lw=2.0, label="backward-fill")
    a1.axhline(cap / NM, color="#d62728", lw=1.0, ls="--", label=r"$\pi_{\max}/(Nm)$")
    a1.axvspan(w["s_a"], w["u_star"], color="#ffd966", alpha=0.35, lw=0)
    ymax = a1.get_ylim()[1]
    a1.set_ylim(0, ymax * 1.55)
    y_arrow = ymax * 1.12
    a1.annotate("", xy=(w["u_star"], y_arrow), xytext=(w["s_a"], y_arrow),
                arrowprops=dict(arrowstyle="<->", lw=1.2, color="#7f6000"))
    a1.text((w["s_a"] + w["u_star"]) / 2, y_arrow + 0.025 * ymax, rf"$|\mathcal{{W}}|={w['W']}$ days",
            ha="center", va="bottom", fontsize=9, color="#7f6000")
    y2 = ymax * 1.34
    a1.annotate("", xy=(w["u_star"] + n_d + 1, y2), xytext=(w["s_a"], y2),
                arrowprops=dict(arrowstyle="<->", lw=1.2, color="#1f4e79"))
    a1.text((w["s_a"] + w["u_star"] + n_d + 1) / 2, y2 + 0.025 * ymax,
            rf"$H_{{\min}}=|\mathcal{{W}}|+n_d={w['H_min']}$ days", ha="center", va="bottom",
            fontsize=9, color="#1f4e79")
    a1.axvline(w["s_a"], color="#7f6000", lw=0.8); a1.axvline(w["u_star"], color="#7f6000", lw=0.8)
    a1.set_xlabel("Day"); a1.set_xlim(0, T); a1.set_ylabel(DRUG_LABEL)
    a1.set_title(rf"(a) Anticipation window $\mathcal{{W}}=[s_a,u^\ast]$ at $\pi_{{\max}}={cap:,.0f}$")
    a1.legend(loc="upper left", frameon=False, fontsize=8)
    a1.text(w["s_a"] - 0.6, 0.03 * ymax, rf"$s_a={w['s_a']}$", ha="right", fontsize=8.5, color="#7f6000")
    a1.text(w["u_star"] + 0.6, 0.03 * ymax, rf"$u^\ast={w['u_star']}$", ha="left", fontsize=8.5, color="#7f6000")
    pred = np.array([r["H_min"] for r in rows]); emp = np.array([r["H0"] for r in rows])
    lo, hi = min(pred.min(), emp.min()) - 2, max(pred.max(), emp.max()) + 2
    a2.plot([lo, hi], [lo, hi], color="#7f7f7f", lw=1.2, ls="--", label=r"$H_0 = H_{\min}$")
    a2.scatter(pred, emp, s=38, color="#1f77b4", zorder=3, label="empirical (MPC sweep)")
    for r in rows:
        a2.annotate(f"{r['cap']/1000:.0f}k", (r["H_min"], r["H0"]), textcoords="offset points",
                    xytext=(6, -11), fontsize=8)
    a2.set_xlim(lo, hi); a2.set_ylim(lo, hi)
    a2.set_xlabel(r"Predicted $H_{\min}=|\mathcal{W}|+n_d$ (days)")
    a2.set_ylabel(r"Smallest zero-shortage horizon $H_0$ (days)")
    a2.set_title(r"(b) Formula versus MPC sweep for several $\pi_{\max}$")
    a2.legend(loc="upper left", frameon=False, fontsize=8); a2.set_aspect("equal", adjustable="box")
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


# ----------------------------------------------------------------------------
def main(quick=False):
    global DELTA
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    t0 = time.time()
    e1, e2 = verify_identities(CFG, PI_MAX)
    M.write_csv(os.path.join(TAB, "tab_mpc_identities.csv"), ["identity", "max_abs_error"],
                [["E_t = (C-L)(t-n_d-1)", f"{e1:.3e}"], ["max Ph = pi_max + max(C-L)", f"{e2:.3e}"]])
    print(f"identities: {e1:.2e} {e2:.2e}", flush=True)

    caps = [75_000] if quick else CAPS_VAL
    rows, sweeps = [], {}
    for cap in caps:
        w = M.window_quantities(CFG.with_(pi_max=cap), cap)
        Hs = list(range(H_START, w["H_min"] + 7))
        sw = sweep(CFG, cap, Hs)
        H0 = first_solving(sw, Hs)
        Hs_cost, Jmin = cost_minimising(sw, Hs)
        rows.append(dict(cap=cap, s_a=w["s_a"], u_star=w["u_star"], W=w["W"], H_min=w["H_min"], H0=H0,
                         H_cost=Hs_cost, J_H0=sw[H0]["J"], J_min=Jmin,
                         dJ=sw[H0]["J"] - Jmin, dJ_pct=100 * (sw[H0]["J"] - Jmin) / Jmin))
        sweeps[cap] = (w, sw, Hs)
        print(f"cap {cap:>6,.0f}: s_a={w['s_a']} u*={w['u_star']} |W|={w['W']} H_min={w['H_min']} "
              f"H0={H0} H*={Hs_cost}  dJ={sw[H0]['J'] - Jmin:.0f}  [{time.time()-t0:.0f}s]", flush=True)
    M.write_csv(os.path.join(TAB, "tab5_horizon_formula.csv"),
                ["pi_max", "s_a", "u_star", "W", "H_min", "H0_zero_shortage", "H_star_cost_min",
                 "J(H0)", "J_min", "J(H0)-J(H*)_dose_days", "excess_pct"],
                [[r["cap"], r["s_a"], r["u_star"], r["W"], r["H_min"], r["H0"], r["H_cost"],
                  f"{r['J_H0']:.0f}", f"{r['J_min']:.0f}", f"{r['dJ']:.1f}", f"{r['dJ_pct']:.5f}"] for r in rows])

    w, sw, Hs = sweeps[75_000]
    c75 = CFG.with_(pi_max=PI_MAX)
    H0 = first_solving(sw, Hs)
    H_cost, _ = cost_minimising(sw, Hs)
    res_bf = M.simulate(c75, w["pi"])
    mt_bf = M.metrics(c75, res_bf, w["pi"])
    J_bf = mt_bf["J_raw"]
    Hs_plot = [H for H in Hs if H <= H0 + H_EXTRA]

    # Table 3
    M.write_csv(os.path.join(TAB, "tab3_mpc_sweep.csv"),
                ["H", "sum_E_minus", "sum_E_plus", "J", "J_over_J_BF"],
                [[H, f"{sw[H]['short']:.0f}", f"{sw[H]['excess']:.0f}", f"{sw[H]['J']:.0f}",
                  f"{sw[H]['J']/J_bf:.3f}"] for H in Hs_plot] + [["BF", "0", f"{mt_bf['excess_all']:.0f}", f"{J_bf:.0f}", "1.000"]])

    # Table 4
    t4 = []
    for H in Hs_plot:
        pi, res = sw[H]["pi"], sw[H]["res"]
        E = res["Ph"] - m * res["Pr"]; Em = np.maximum(-E, 0)
        sat = np.where(pi >= PI_MAX - 1e-6)[0]; bad = np.where(Em > 1.0)[0]
        t4.append([H, f"{sat.min()}-{sat.max()}", len(sat), f"{res['Ph'].max():.0f}", int(res["Ph"].argmax()),
                   f"{bad.min()}-{bad.max()}" if len(bad) else "none", f"{Em.max():.0f}" if len(bad) else "0",
                   int(Em.argmax()) if len(bad) else "", f"{pi.sum():.0f}"])
    sat_bf = np.where(w["pi"] >= PI_MAX - 1e-6)[0]
    t4.append(["BF", f"{sat_bf.min()}-{sat_bf.max()}", len(sat_bf), f"{res_bf['Ph'].max():.0f}",
               int(res_bf["Ph"].argmax()), "none", "0", "", f"{w['pi'].sum():.0f}"])
    M.write_csv(os.path.join(TAB, "tab4_mpc_structure.csv"),
                ["H", "saturated_days", "n_saturated", "peak_Ph", "peak_Ph_day", "shortage_days",
                 "peak_shortage", "peak_shortage_day", "total_production"], t4)

    # Section 5.3.4: MPC at H* vs backward-fill
    pH = sw[H_cost]["pi"]; diff = pH - w["pi"]
    big = np.where(np.abs(diff) > 1.0)[0]
    mt_h = M.metrics(c75, sw[H_cost]["res"], pH)
    rows34 = [["H0", H_cost], ["days with |pi_MPC - pi_BF| > 1 unit", " ".join(map(str, big))],
              ["deviations (units)", " ".join(f"{diff[d]:.1f}" for d in big)],
              ["max |deviation| elsewhere", f"{np.abs(np.delete(diff, big)).max():.3f}"],
              ["largest deviation / peak requirement", f"{np.abs(diff).max()/w['free'].max():.4%}"],
              ["largest deviation / pi_max", f"{np.abs(diff).max()/PI_MAX:.4%}"],
              ["total production MPC", f"{pH.sum():.0f}"], ["total production BF", f"{w['pi'].sum():.0f}"],
              ["J_BF", f"{J_bf:.0f}"], ["J_MPC", f"{mt_h['J_raw']:.0f}"], ["J ratio", f"{mt_h['J_raw']/J_bf:.4f}"],
              ["sum E+ BF", f"{mt_bf['excess_all']:.0f}"], ["sum E+ MPC", f"{mt_h['excess_all']:.0f}"],
              ["sum E+ BF / (Nm)", f"{mt_bf['excess_all']/NM:.4f}"], ["sum E+ MPC / (Nm)", f"{mt_h['excess_all']/NM:.4f}"],
              ["sum E+ difference", f"{mt_h['excess_all']-mt_bf['excess_all']:.0f}"],
              ["sum E+ difference pct", f"{(mt_h['excess_all']/mt_bf['excess_all']-1):.4%}"],
              ["peak Ph BF", f"{res_bf['Ph'].max():.0f}"], ["peak Ph MPC", f"{sw[H_cost]['res']['Ph'].max():.0f}"],
              ["peak Ph difference pct", f"{(sw[H_cost]['res']['Ph'].max()/res_bf['Ph'].max()-1):.4%}"],
              ["peak Ph day BF / MPC", f"{int(res_bf['Ph'].argmax())} / {int(sw[H_cost]['res']['Ph'].argmax())}"],
              ["smoothing offset E* = delta (cs-ch)/(2 sqrt(cs ch)) [doses]",
               f"{(DELTA*SC)*(CFG.c_s-CFG.c_h)/(2*np.sqrt(CFG.c_s*CFG.c_h)):.2f}"]]
    M.write_csv(os.path.join(TAB, "tab_mpc_vs_bf_sec534.csv"), ["quantity", "value"], rows34)

    # Table 6: smoothing sensitivity (manuscript caption says H=21; original script used H=30 -> run both)
    t6, d_keep = [], DELTA
    for Hchk in ([H_cost] if quick else [H_cost, 30]):
        for dl in (1e-3, 1e-4, 1e-5):
            DELTA = dl
            pi_ = run_mpc(c75, Hchk, PI_MAX, dl); ev = evaluate(c75, pi_)
            off = pi_[0] - w["pi"][0]
            pred = (CFG.c_s - CFG.c_h) / (2 * np.sqrt(CFG.c_s * CFG.c_h)) * dl * SC
            t6.append([Hchk, f"1e{int(np.log10(dl))} ({dl*SC:g})", f"{off:.2f}", f"{pred:.2f}",
                       f"{ev['J']/J_bf:.5f}", f"{ev['excess']-mt_bf['excess_all']:.0f}"])
    DELTA = d_keep
    M.write_csv(os.path.join(TAB, "tab6_mpc_smoothing.csv"),
                ["H", "delta_scaled(doses)", "offset_doses", "predicted_E_star", "J_over_J_BF", "sumE+_minus_BF"], t6)

    fig_sweep(Hs_plot, sw, J_bf, H0, w["H_min"], "mpc_horizon_sweep.pdf")
    sel = sorted(set(h for h in [10, 13, 16, H0 - 1, H0] if h in sw))
    fig_traj(sel, sw, w, PI_MAX, "mpc_horizon_trajectories.pdf")
    fig_formula(w, PI_MAX, rows, "mpc_horizon_formula.pdf")
    M.write_csv(os.path.join(TAB, "config_mpc.csv"), ["config", "parameter", "value"],
                M.config_rows(CFG, "mpc") + [("mpc", "kappa", KAPPA), ("mpc", "delta_doses", DELTA * SC),
                                             ("mpc", "tol_dose_days", TOL)])
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
