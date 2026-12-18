"""
exp_realcurve.py -- E6: real-season case study (R2.13, R2.11, R3).  Reworked version of the FluView experiment.

Data: CDC ILINet national weighted ILI (wILI), via the Delphi Epidata API, saved to a CSV (fluview_nat_201040_202620.csv).
NOTE: the file has no specimen/positivity columns, so the proxy is the baseline-subtracted wILI only.
Season Y runs from epiweek Y40 to (Y+1)20.  Excess proxy y_w = max(wILI_w - baseline, 0)/100, baseline = median wILI of the
PRECEDING summer (epiweeks 20-36) -- information available at the start of the season.

Truth (what the pharmacy sees): daily demand = c_S * N * weekly proxy, flat within a week.  c_S is calibrated on PAST
seasons only (an average past season = 6% of N prescribed patients).  m = 10 doses per patient.
Plant: the paper's drug side (queue Pr, delivery pipeline of n_d stages, hard min), see exp_delay.drug_run.

Retrospective benchmark: controllers use past seasons and published weeks (LAG_WEEKS after they end).  Finalised
(revised) surveillance values are used, and seasons are selected using their own peak.  Set REACTIVE_DATA=daily to give
the reactive policy same-day demand.
  hindsight plan : backward-fill on the realised demand (reference; shows what is avoidable under the cap)
  naive          : plan made once at t = 0 from the prior (beta0, seed0, amplitude A0)
  adaptive       : every 7 days (weekly data release) re-fit (beta, seed, amplitude) with a penalty towards the prior, replan by backward-fill
  forecast+base-stock : same fitted forecast, order-up-to the demand of the protection interval (n_d + 1 days) + safety stock; no backward-fill
  reactive       : order-up-to with a 7-day moving average of the observed demand (as in the paper, untuned)
  reactive (tuned): window and safety factor tuned on the previous seasons only
Capacity: pi_max = ratio x the weighted mean peak of past seasons; initial stock s0 is a multiple of the same quantity.
Metrics: the paper's (E = Ph - m Pr incl. the queue; dose-days / (Nm)).
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import model as M
import libfit

OUT = os.environ.get("OUT", "out")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
CSV = os.environ.get("FLUCSV", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fluview_nat_201040_202620.csv"))
N, m, n_i, n_d = 1_000_000, 10.0, 3, 2
NM = N * m
CAP_RATIO, TARGET_SHARE, DECAY, K_PRIOR, Y_REVEAL = 0.85, 0.06, 0.65, 4, 7
C_S_COST, C_H_COST, TOL_REL = 100.0, 1.0, 0.01
LAG_WEEKS = 1                                    # week w becomes usable one week after it ends
# "same": the reactive policy sees the same delayed data as the model-based ones; "daily": it sees same-day demand
REACTIVE_DATA = os.environ.get("REACTIVE_DATA", "same")
LIB = libfit.Library(n_i=n_i, T=250)


# ------------------------------------------------------------------ data
def load_seasons(path=CSV):
    d = pd.read_csv(path)
    w = d.set_index("epiweek")["wili"].astype(float)
    seasons = {}
    for Y in range(2010, 2026):
        weeks = [Y * 100 + k for k in range(40, 54) if Y * 100 + k in w.index] + [(Y + 1) * 100 + k for k in range(1, 21)]
        if not all(wk in w.index for wk in weeks) or len(weeks) < 30:
            continue
        summer = [Y * 100 + k for k in range(20, 37) if Y * 100 + k in w.index]
        if len(summer) < 5:
            summer = [(Y + 1) * 100 + k for k in range(20, 37) if (Y + 1) * 100 + k in w.index]
        base = float(np.median([w[s] for s in summer]))
        y = np.maximum(np.array([w[wk] for wk in weeks]) - base, 0.0) / 100.0
        seasons[Y] = dict(label=f"{Y}-{str(Y+1)[2:]}", weeks=weeks, y=y, base=base, peak=float(y.max()),
                          peak_week=weeks[int(y.argmax())], nw=len(weeks))
    return seasons


def daily_proxy(y):
    return np.repeat(np.clip(y, 0.0, None), 7)      # flat within each week: no day depends on a later week


# ------------------------------------------------------------------ fitting with the library
def weekly_O(nw):
    return LIB.O[:, :, : 7 * nw].reshape(len(LIB.betas), len(LIB.log_seeds), nw, 7).mean(axis=-1)


def fit_past(y):
    nw = len(y)
    Ow = weekly_O(nw)
    num, den = (Ow * y).sum(-1), (Ow ** 2).sum(-1)
    sse = (y ** 2).sum() - np.where(den > 0, num ** 2 / np.maximum(den, 1e-30), 0.0)
    b, s = np.unravel_index(int(np.argmin(sse)), sse.shape)
    return float(LIB.betas[b]), float(LIB.log_seeds[s]), float(num[b, s] / den[b, s])


class Prior:
    def __init__(self, past):
        fits = [fit_past(p["y"]) for p in past]
        K = len(past)
        wts = np.array([DECAY ** (K - 1 - k) for k in range(K)]); wts /= wts.sum()
        mass = np.array([p["y"].sum() for p in past])
        self.beta0 = float(np.dot(wts, [f[0] for f in fits]))
        self.ls0 = float(np.dot(wts, [f[1] for f in fits]))
        self.M0 = float(np.dot(wts, mass))
        sd = lambda v: float(np.sqrt(np.dot(wts, (np.array(v) - np.dot(wts, v)) ** 2)))
        self.s_beta = max(sd([f[0] for f in fits]), 0.05)
        self.s_ls = max(sd([f[1] for f in fits]), 1.0)
        self.s_a = max(sd(np.log(mass / self.M0)), 0.3)
        self.sig_y = 0.1 * float(np.dot(wts, [p["peak"] for p in past]))
        self.fits = fits
        self.peak0 = float(np.dot(wts, [p["peak"] for p in past]))

    def fit(self, y_rev, nw):
        """Penalised fit of (beta, seed, amplitude) to the revealed weeks y_rev (may be empty -> the prior)."""
        Ow = weekly_O(nw)
        massmodel = np.maximum(Ow.sum(-1), 1e-30)
        Aprior = self.M0 / massmodel
        a_grid = np.linspace(-1.5, 1.5, 31)
        B = (LIB.betas[:, None] - self.beta0) / self.s_beta
        S = (LIB.log_seeds[None, :] - self.ls0) / self.s_ls
        base_pen = B ** 2 + S ** 2
        k = len(y_rev)
        best = (np.inf, None)
        for a in a_grid:
            loss = base_pen + (a / self.s_a) ** 2
            if k:
                pred = (Aprior * np.exp(a))[:, :, None] * Ow[:, :, :k]
                loss = loss + (((pred - y_rev) / self.sig_y) ** 2).sum(-1)
            j = int(np.argmin(loss))
            if loss.flat[j] < best[0]:
                bi, si = np.unravel_index(j, loss.shape)
                best = (float(loss.flat[j]), (int(bi), int(si), float(Aprior[bi, si] * np.exp(a))))
        return best[1]                                   # (beta index, seed index, amplitude)


# ------------------------------------------------------------------ plant, metrics, policies
def run_plant(policy, patients, s0, cap, T):
    Pr, Ph, pipe = 0.0, s0, np.zeros(n_d)
    pis, E = [], [Ph - m * Pr]
    for t in range(T):
        k = t // Y_REVEAL - LAG_WEEKS                       # number of published weeks
        published = m * patients[Y_REVEAL * (k - 1)] if k >= 1 else 0.0
        obs = dict(Ph=Ph, Pr=Pr, pipe=float(pipe.sum()), dose_today=m * patients[t], published=published)
        u = float(np.clip(policy.act(t, obs), 0.0, cap))
        pis.append(u)
        treat = min(Pr, Ph / m)
        Pr_n = Pr + patients[t] - treat
        Ph_n = Ph + pipe[-1] - min(m * Pr, Ph)
        pipe = np.concatenate([[u], pipe[:-1]])
        Pr, Ph = Pr_n, Ph_n
        E.append(Ph - m * Pr)
    return np.array(pis), np.array(E)


def kpis(pi, E, s0, dose, cap):
    T = len(pi)
    TOL = TOL_REL * dose.max()                    # a stockout day: unmet demand above 1% of the peak daily demand
    Em, Eb = np.maximum(-E, 0.0), np.maximum(E - s0, 0.0)
    D = dose.sum()
    so = int((Em[:-1] > TOL).sum())
    J = (C_S_COST * Em[:-1] + C_H_COST * np.maximum(E[:-1], 0)).sum() + C_S_COST * Em[-1]
    return dict(unmet=Em[:-1].sum() / NM, peak_short_pct=100 * Em.max() / dose.max(), stockout_days=so,
                excess=Eb[:-1].sum() / NM, hold=np.maximum(E[:-1], 0).sum() / NM, peak_stock_pct=100 * (E + 0).max() / D, service=1 - so / T, J_norm=J / D,
                prod_cv=float(np.std(pi) / np.mean(pi)) if pi.mean() > 0 else np.nan)


class Plan:
    """naive (fits=None) and adaptive feedforward with backward-fill."""
    def __init__(self, cfg, prior, nw, dd_fn, fits):
        self.cfg, self.prior, self.nw, self.dd_fn, self.fits, self.Rprod = cfg, prior, nw, dd_fn, fits, 0.0
        self.plan = M.make_plan(cfg, self._L(0), 0, 0.0)

    def _L(self, t):
        return np.cumsum(self.dd_fn(t))[n_d : n_d + self.cfg.T]

    def act(self, t, obs):
        if self.fits is not None and t > 0 and t % Y_REVEAL == 0 and t // Y_REVEAL <= self.nw:
            self.plan = M.make_plan(self.cfg, self._L(t), t, self.Rprod)
        u = float(self.plan[t]); self.Rprod += u
        return u


class BaseStock:
    def __init__(self, cap, s0, dd_fn, W=None, g=0.0, mode="forecast", key="dose_today"):
        self.key = key
        self.cap, self.s0, self.dd_fn, self.W, self.g, self.mode, self.hist = cap, s0, dd_fn, W, g, mode, []

    def act(self, t, obs):
        if self.mode == "forecast":
            dd = self.dd_fn(t)
            Sbar = dd[t : t + n_d + 1].sum() + self.s0
        else:
            self.hist.append(obs[self.key])
            dhat = float(np.mean(self.hist[-self.W:]))
            Sbar = (n_d + 1) * (1 + self.g) * dhat + self.s0
        IP = obs["Ph"] + obs["pipe"] - m * obs["Pr"]
        return min(self.cap, max(0.0, Sbar - IP))


def season_setup(sea, prior, c_S, cap_ratio=CAP_RATIO):
    y = sea["y"]; nw = sea["nw"]; T = 7 * nw
    patients = N * c_S * daily_proxy(y)
    dose = m * patients
    peak0_dose = m * N * c_S * prior.peak0                    # prior mean peak daily dose demand (known before the season)
    cap = cap_ratio * peak0_dose                              # ceiling set from past seasons only
    Ltrue = np.cumsum(np.concatenate([dose, np.zeros(n_d)]))[n_d : n_d + T]
    pifeas = max(Ltrue[s] / (s + 1) for s in range(T))
    return dict(y=y, nw=nw, T=T, patients=patients, dose=dose, cap=cap, peak0_dose=peak0_dose, Ltrue=Ltrue, slack=cap / pifeas)


def dd_builder(prior, c_S, y, nw, fits_by_t, t_rev):
    """Daily dose demand over days 0..T+n_d+2: observed weekly values for revealed days, model forecast (level-anchored) afterwards."""
    L = nw * 7 + n_d + 3
    Ow = weekly_O(nw)
    def fn(t):
        k = t_rev(t)
        bi, si, A = fits_by_t[k]
        d = m * N * c_S * A * LIB.O[bi, si, :L]
        if k > 0:
            model_last = A * Ow[bi, si, k - 1]
            f = float(np.clip(y[k - 1] / model_last, 0.5, 2.0)) if model_last > 1e-12 and y[k - 1] > 0 else 1.0
            d[7 * k :] *= f
            d[: 7 * k] = np.repeat(m * N * c_S * y[:k], 7)
        return d
    return fn


_CTX = {}


def make_ctx(Y, seasons, included):
    """Everything about season Y that does not depend on the cap or on tuning (prior, calibration, weekly fits)."""
    if Y in _CTX:
        return _CTX[Y]
    past = [seasons[y] for y in included if y < Y][-K_PRIOR:]
    prior = Prior(past)
    c_S = TARGET_SHARE / np.mean([daily_proxy(p["y"]).sum() for p in past])
    sea = seasons[Y]; nw = sea["nw"]
    fits = {k: prior.fit(sea["y"][:k], nw) for k in range(0, nw + 1)}
    ctx = dict(Y=Y, sea=sea, prior=prior, c_S=c_S, nw=nw, fits=fits,
               fn_adapt=dd_builder(prior, c_S, sea["y"], nw, fits, lambda t: max(min(t // Y_REVEAL, nw) - LAG_WEEKS, 0)),
               fn_naive=dd_builder(prior, c_S, sea["y"], nw, {0: fits[0]}, lambda t: 0))
    _CTX[Y] = ctx
    return ctx


BUFFERS = (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)          # safety stock as a multiple of the prior mean peak daily demand
WG = [(W, g) for W in (3, 5, 7, 10, 14) for g in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)]


def run_policy(ctx, S, name, params):
    T, nw, cap = S["T"], ctx["nw"], S["cap"]
    b = params.get("b", 0.05)
    s0 = b * S["peak0_dose"]
    cfg = M.Config(N=N, n_i=n_i, n_d=n_d, rho=1.0, m=m, T=T, pi_max=cap, s0=s0)
    if name == "hindsight plan":
        pol = type("P", (), {"plan": M.make_plan(cfg, S["Ltrue"], 0, 0.0), "act": lambda self, t, o: self.plan[t]})()
    elif name == "naive":
        pol = Plan(cfg, ctx["prior"], nw, ctx["fn_naive"], None)
    elif name == "adaptive":
        pol = Plan(cfg, ctx["prior"], nw, ctx["fn_adapt"], ctx["fits"])
    elif name == "forecast + base-stock":
        pol = BaseStock(cap, s0, ctx["fn_adapt"], mode="forecast")
    elif name == "reactive":
        pol = BaseStock(cap, s0, None, W=params.get("W", 7), g=params.get("g", 0.0), mode="reactive",
                        key="published" if REACTIVE_DATA == "same" else "dose_today")
    pi, E = run_plant(pol, S["patients"], s0, cap, T)
    return dict(pi=pi, E=E, s0=s0, **kpis(pi, E, s0, S["dose"], cap))


def tune(name, Ye, seasons, included, cap_ratio):
    """Choose parameters by mean J on the previous seasons only (each with its own prior)."""
    prev = [Y for Y in included if Y < Ye][-K_PRIOR:]
    prev = [Y for Y in prev if len([y for y in included if y < Y]) >= 2]
    ctxs = []
    for Yp in prev:
        c = make_ctx(Yp, seasons, included)
        ctxs.append((c, season_setup(c["sea"], c["prior"], c["c_S"], cap_ratio)))
    grid = [dict(b=b) for b in BUFFERS] if name in ("adaptive", "forecast + base-stock") else [dict(W=W, g=g, b=b) for (W, g) in WG for b in BUFFERS]
    best, bestJ = grid[0], np.inf
    for prm in grid:
        J = np.mean([run_policy(c, S, name, prm)["J_norm"] for c, S in ctxs])
        if J < bestJ:
            best, bestJ = prm, J
    return best


POLICIES = ["hindsight plan", "naive", "adaptive", "adaptive (tuned buffer)", "forecast + base-stock", "reactive (W=7)", "reactive (tuned)"]


def evaluate_season(Ye, seasons, included, cap_ratio=CAP_RATIO):
    ctx = make_ctx(Ye, seasons, included)
    S = season_setup(ctx["sea"], ctx["prior"], ctx["c_S"], cap_ratio)
    res = {}
    res["hindsight plan"] = run_policy(ctx, S, "hindsight plan", {})
    res["naive"] = run_policy(ctx, S, "naive", {})
    res["adaptive"] = run_policy(ctx, S, "adaptive", {})
    pb = tune("adaptive", Ye, seasons, included, cap_ratio)
    res["adaptive (tuned buffer)"] = run_policy(ctx, S, "adaptive", pb); res["adaptive (tuned buffer)"]["params"] = pb
    pf = tune("forecast + base-stock", Ye, seasons, included, cap_ratio)
    res["forecast + base-stock"] = run_policy(ctx, S, "forecast + base-stock", pf); res["forecast + base-stock"]["params"] = pf
    res["reactive (W=7)"] = run_policy(ctx, S, "reactive", dict(W=7, g=0.0, b=0.05))
    pr_ = tune("reactive", Ye, seasons, included, cap_ratio)
    res["reactive (tuned)"] = run_policy(ctx, S, "reactive", pr_); res["reactive (tuned)"]["params"] = pr_
    res["_meta"] = dict(slack=S["slack"], cap=S["cap"], dose=S["dose"], T=S["T"], fits=ctx["fits"], c_S=ctx["c_S"], nw=ctx["nw"])
    return res


def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    seasons = load_seasons()
    included = [Y for Y in sorted(seasons) if seasons[Y]["peak"] >= 0.01 and seasons[Y]["weeks"].index(seasons[Y]["peak_week"]) < seasons[Y]["nw"] - 3]
    rows = []
    for Y in sorted(seasons):
        b_, ls_, A_ = fit_past(seasons[Y]["y"])
        rows.append([seasons[Y]["label"], f"{seasons[Y]['base']:.2f}", f"{100*seasons[Y]['peak']:.2f}", seasons[Y]["peak_week"],
                     f"{b_:.2f}", f"{b_*n_i:.2f}", int(Y in included)])
    M.write_csv(os.path.join(TAB, "tab_realcurve_seasons.csv"),
                ["season", "baseline_wILI_pct", "peak_excess_pct_points", "peak_epiweek", "fitted_beta_per_day", "fitted_R0_(beta*n_i)", "included"], rows)
    eval_years = [Y for Y in included if len([y for y in included if y < Y]) >= K_PRIOR]
    cols = ["unmet", "peak_short_pct", "stockout_days", "excess", "hold", "peak_stock_pct", "service", "prod_cv"]
    allres, summ_rows, long = {}, [], []
    for cr in (0.85, 0.70, 0.60):
        res = {Y: evaluate_season(Y, seasons, included, cr) for Y in eval_years}
        allres[cr] = res
        sl = np.median([res[Y]["_meta"]["slack"] for Y in eval_years])
        for p in POLICIES:
            v = {c: np.array([res[Y][p][c] for Y in eval_years], float) for c in cols}
            summ_rows.append([cr, f"{sl:.2f}", p] + [f"{np.median(v[c]):.4g}" for c in cols] + [f"{np.percentile(v['unmet'],25):.3g}-{np.percentile(v['unmet'],75):.3g}"])
        print(f"cap ratio {cr}: median slack {sl:.2f}", {p: round(float(np.median([res[Y][p]['unmet'] for Y in eval_years])), 4) for p in POLICIES}, flush=True)
        if cr == 0.85:
            for Y in eval_years:
                for p in POLICIES:
                    k = res[Y][p]
                    long.append([seasons[Y]["label"], f"{res[Y]['_meta']['slack']:.2f}", p] + [f"{k[c]:.5g}" for c in cols])
    M.write_csv(os.path.join(TAB, "tab_realcurve_by_season.csv"), ["season", "cap_slack", "policy"] + cols, long)
    M.write_csv(os.path.join(TAB, "tab_realcurve_summary.csv"), ["cap_over_peak", "median_slack", "policy"] + [c + "_median" for c in cols] + ["unmet_IQR"], summ_rows)
    r85 = allres[0.85]
    wins = sum(r85[Y]["adaptive"]["unmet"] < r85[Y]["naive"]["unmet"] for Y in eval_years)
    fb = np.array([f[0] for f in [fit_past(seasons[Y]["y"]) for Y in included]]) * n_i
    M.write_csv(os.path.join(TAB, "tab_realcurve_facts.csv"), ["quantity", "value"],
                [["evaluation seasons", ", ".join(seasons[Y]["label"] for Y in eval_years)], ["n seasons", len(eval_years)],
                 ["adaptive (re-fitted) has less unmet demand than naive in", f"{wins} of {len(eval_years)} seasons"],
                 ["median naive / adaptive unmet at cap 0.85 (dose-days/Nm)", f"{np.median([r85[Y]['naive']['unmet'] for Y in eval_years]):.3f} / {np.median([r85[Y]['adaptive']['unmet'] for Y in eval_years]):.3f}"],
                 ["fitted R0 = beta*n_i over the included seasons: min, median, max", f"{fb.min():.2f}, {np.median(fb):.2f}, {fb.max():.2f}"],
                 ["hindsight plan: seasons with zero stockout days (cap 0.85)", sum(r85[Y]['hindsight plan']['stockout_days'] <= 2 for Y in eval_years)],
                 ["data", "CDC ILINet national wILI via Delphi Epidata (finalised values); no positivity weighting"]])
    mpl.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    colors = {"hindsight plan": "k", "naive": "#d95f02", "adaptive": "#1b9e77", "adaptive (tuned buffer)": "#66a61e", "forecast + base-stock": "#7570b3",
              "reactive (W=7)": "#e7298a", "reactive (tuned)": "#a6761d"}
    Ye = 2025 if 2025 in r85 else eval_years[-1]
    r = r85[Ye]; meta = r["_meta"]; T = meta["T"]; day = np.arange(T)
    fig, ax = plt.subplots(3, 1, figsize=(7.4, 8.2), sharex=True, constrained_layout=True)
    ax[0].plot(day, meta["dose"] / NM, color="k", lw=1.6, label="demand proxy (weekly)")
    pf = meta["fits"][0]
    ax[0].plot(day, m * N * meta["c_S"] * pf[2] * LIB.O[pf[0], pf[1], :T] / NM, color="#d95f02", ls="--", label="naive forecast (prior)")
    fl = meta["fits"][meta["nw"]]
    ax[0].plot(day, m * N * meta["c_S"] * fl[2] * LIB.O[fl[0], fl[1], :T] / NM, color="#1b9e77", ls="--", label="final fit")
    ax[0].axhline(meta["cap"] / NM, color="#d62728", ls=":", label=r"$\pi_{\max}$")
    ax[0].set_ylabel(r"dose demand $/(Nm)$"); ax[0].legend(frameon=False, fontsize=7.5)
    ax[0].set_title(f"(a) season {seasons[Ye]['label']}: observed demand and the single-wave model")
    show = ["hindsight plan", "naive", "adaptive (tuned buffer)", "forecast + base-stock", "reactive (tuned)"]
    for p in show:
        ax[1].plot(day, r[p]["pi"] / NM, color=colors[p], lw=1.4, ls="--" if p == "hindsight plan" else "-", label=p)
        ax[2].plot(np.arange(T + 1), r[p]["E"] / NM, color=colors[p], lw=1.4, ls="--" if p == "hindsight plan" else "-")
    ax[1].set_ylabel(r"production $\pi_t/(Nm)$"); ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) production")
    ax[2].axhline(0, color="k", lw=0.7); ax[2].set_ylabel(r"net inventory $E_t/(Nm)$"); ax[2].set_xlabel("day of season (from epiweek 40)")
    ax[2].set_title("(c) net inventory (negative = unmet demand)")
    fig.savefig(os.path.join(FIG, "realcurve_case_study.pdf")); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(7.8, 3.6), constrained_layout=True)
    for a, cr in zip(ax, (0.85, 0.70, 0.60)):
        for i_, p in enumerate(POLICIES):
            v = [allres[cr][Y][p]["unmet"] for Y in eval_years]
            a.scatter(np.full(len(v), i_) + np.linspace(-0.12, 0.12, len(v)), np.maximum(v, 1e-5), s=10, color=colors[p], alpha=0.8)
            a.hlines(max(np.median(v), 1e-5), i_ - 0.28, i_ + 0.28, color="k", lw=1.4)
        a.set_yscale("log"); a.set_xticks(range(len(POLICIES))); a.set_xticklabels([p.replace(" (", "\n(").replace(" + ", "+\n") for p in POLICIES], fontsize=5.5, rotation=60, ha="right")
        a.set_title(rf"cap = {cr:.2f} x past peak (median slack {np.median([allres[cr][Y]['_meta']['slack'] for Y in eval_years]):.2f})", fontsize=8)
        a.grid(alpha=0.25, axis="y")
    ax[0].set_ylabel(r"unmet demand $\sum E^-/(Nm)$ (log)")
    fig.savefig(os.path.join(FIG, "realcurve_multi_season.pdf")); plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
