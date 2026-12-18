"""
exp_noise.py -- E3 (O4): controlled noise study (R2.11, R2.13, R3: noise, reporting, delays, multi-parameter uncertainty, fair baselines).

Truth (per replicate): stochastic transmission on the 3-stage chain (Poisson new infections, beta = R0/3, seed ~ logU(50,200)),
  presenting patients P_u = infection cohorts spread over a delay distribution (fixed d=3, or narrow {2,3,4} 25/50/25),
  prescribed demand D_u ~ Binomial(P_u, rho = 0.3), 10 doses per patient, ceiling pi_max = 75,000, initial stock 5,000.
Observation: reported cases y_u ~ NegBin(mean r P_{u-lag}, dispersion 20) ('high' noise: r = 0.5, lag 2 days) or y_u = P_u ('low').
Controllers know rho, m, N, n_i = 3, n_d = 2, r and the lag; they must estimate beta and the seed from y (grid fit, penalised towards a prior
that is wrong by eps ~ U(-20%, +20%) in beta and 100 in the seed).  They never see the truth.
Policies: hindsight plan | naive | adaptive (re-fit every Y = 5 days from day 3, backward-fill) | adaptive with tuned buffer |
  adaptive delay-aware (knows the delay distribution) | forecast + base-stock (tuned buffer) | reactive (untuned) | reactive (tuned).
Tuned parameters are chosen on separate training epidemics (R0 in {1.4, 1.6, 1.8}).
"""
import os
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import model as M
import libfit
import exp_realcurve as RC

OUT = os.environ.get("OUT", "out")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
N, m, rho, n_i, n_d = 1_000_000, 10.0, 0.3, 3, 2
T, CAP, S0, Y_RE = 120, 75_000.0, 5_000.0, 5
LIB = libfit.Library(n_i=n_i, T=T + 20)
DELAYS = {"fixed": {3: 1.0}, "narrow": {2: 0.25, 3: 0.5, 4: 0.25}}
NOISES = {"low": dict(r=1.0, lag=0, phi=None), "high": dict(r=0.5, lag=2, phi=20.0)}
R0S = (1.3, 1.5, 1.7, 1.9)
POL = ["hindsight plan", "naive", "adaptive", "adaptive (tuned buffer)", "adaptive, delay-aware", "forecast + base-stock", "reactive (W=7)", "reactive (tuned)"]
_PLIB = {}


def pres_lib(name):
    if name not in _PLIB:
        _PLIB[name] = LIB.presenters(DELAYS[name]) if name != "fixed" else LIB.O
    return _PLIB[name]


# ---------------------------------------------------------------- truth and observation
def truth(R0, seed, delay, rng):
    beta = R0 / n_i
    S = N - seed; I = np.array([seed, 0, 0]); F = np.zeros(T + 20, dtype=int)
    for t in range(T + 10):
        f = int(min(rng.poisson(beta * S * I.sum() / N), S)); S -= f; I = np.array([f, I[0], I[1]]); F[t] = f
    P = np.zeros(T + 40)
    ds, ps = zip(*DELAYS[delay].items())
    for j, c in [(-1, seed)] + [(j, int(F[j])) for j in range(T + 10)]:
        if c == 0:
            continue
        if len(ds) == 1:
            u = j + ds[0]
            if u < len(P): P[u] += c
        else:
            for d, cnt in zip(ds, rng.multinomial(c, ps)):
                u = j + d
                if u < len(P): P[u] += cnt
    P = P[:T + 10]
    D = rng.binomial(P.astype(int), rho)
    return P, D


def observe(P, noise, rng):
    nz = NOISES[noise]
    if nz["phi"] is None:
        return P.copy()
    mean = nz["r"] * P
    lam = rng.gamma(shape=nz["phi"], scale=np.maximum(mean, 1e-9) / nz["phi"])
    return rng.poisson(np.where(mean > 0, lam, 0.0)).astype(float)


# ---------------------------------------------------------------- estimation (grid fit penalised towards the prior)
def fit(Pobs, k, beta0, ls0, plib):
    """Fit (beta, seed) to the corrected presenter counts Pobs[:k]."""
    pred = N * plib[:, :, :k]
    loss = ((LIB.betas[:, None] - beta0) / (0.15 * beta0)) ** 2 + ((LIB.log_seeds[None, :] - ls0) / 0.7) ** 2
    if k > 0:
        loss = loss + (((Pobs[:k] - pred) ** 2) / (pred + 5.0)).sum(axis=-1)
    bi, si = np.unravel_index(int(np.argmin(loss)), loss.shape)
    return int(bi), int(si)


def fits_for(Pobs_corr, noise, beta0, ls0, plib):
    lag = NOISES[noise]["lag"]
    out = {}
    for t in range(0, T):
        if t >= n_i and t % Y_RE == 0:
            out[t] = fit(Pobs_corr, max(t - lag + 1, 0), beta0, ls0, plib)
    out[0] = fit(Pobs_corr, 0, beta0, ls0, plib)
    return out


def forecast_doses(bi, si, plib):
    return rho * m * N * plib[bi, si, : T + n_d + 5]


class PlanD:
    def __init__(self, cfg, fits, plib):
        self.cfg, self.fits, self.plib, self.Rprod, self.cur = cfg, fits, plib, 0.0, fits[0]
        self.plan = M.make_plan(cfg, self._L(self.cur), 0, 0.0)

    def _L(self, f):
        return np.cumsum(forecast_doses(f[0], f[1], self.plib))[n_d : n_d + self.cfg.T]

    def act(self, t, obs):
        if t in self.fits and t >= n_i:
            self.cur = self.fits[t]
            self.plan = M.make_plan(self.cfg, self._L(self.cur), t, self.Rprod)
        u = float(self.plan[t]); self.Rprod += u
        return u


def make_policies(D, Pobs_corr, noise, delay, beta0, ls0, tuned, fits=None):
    plib_fixed, plib_true = pres_lib("fixed"), pres_lib(delay)
    dose = m * D[:T].astype(float)
    Ltrue = np.cumsum(np.concatenate([dose, m * D[T : T + n_d]]))[n_d : n_d + T]
    if fits is None:
        fits = (fits_for(Pobs_corr, noise, beta0, ls0, plib_fixed), fits_for(Pobs_corr, noise, beta0, ls0, plib_true))
    fits_fixed, fits_aware = fits
    peak0 = float(forecast_doses(*fits_fixed[0], plib_fixed).max())
    cfgb = M.Config(N=N, n_i=n_i, n_d=n_d, rho=1.0, m=m, T=T, pi_max=CAP, s0=S0)
    def cfg_s0(s0): return M.Config(N=N, n_i=n_i, n_d=n_d, rho=1.0, m=m, T=T, pi_max=CAP, s0=s0)
    pols = {}
    pols["hindsight plan"] = (type("P", (), {"plan": M.make_plan(cfgb, Ltrue, 0, 0.0), "act": lambda s, t, o: s.plan[t]})(), S0)
    pols["naive"] = (PlanD(cfgb, {0: fits_fixed[0]}, plib_fixed), S0)
    pols["adaptive"] = (PlanD(cfgb, fits_fixed, plib_fixed), S0)
    b = tuned["adaptive"]; pols["adaptive (tuned buffer)"] = (PlanD(cfg_s0(b * peak0), fits_fixed, plib_fixed), b * peak0)
    pols["adaptive, delay-aware"] = (PlanD(cfgb, fits_aware, plib_true), S0)
    # forecast + base-stock: forecast from the latest fit; the latest fit is recomputed at the replan days
    class FBS:
        def __init__(self, s0):
            self.s0, self.cur = s0, fits_fixed[0]
        def act(self, t, obs):
            if t in fits_fixed and t >= n_i: self.cur = fits_fixed[t]
            dd = forecast_doses(*self.cur, plib_fixed)
            IP = obs["Ph"] + obs["pipe"] - m * obs["Pr"]
            return min(CAP, max(0.0, dd[t : t + n_d + 1].sum() + self.s0 - IP))
    b = tuned["fbs"]; pols["forecast + base-stock"] = (FBS(b * peak0), b * peak0)
    lag = NOISES[noise]["lag"]

    class SameData(RC.BaseStock):               # reactive on the same scaled, delayed reports as the fitted model
        def act(self, t, obs):
            seen = m * rho * Pobs_corr[t - lag] if t >= lag else 0.0
            return super().act(t, {**obs, "dose_today": seen})

    Rx = SameData if RC.REACTIVE_DATA == "same" else RC.BaseStock
    pols["reactive (W=7)"] = (Rx(CAP, S0, None, W=7, g=0.0, mode="reactive"), S0)
    W, g, bb = tuned["reactive"]; pols["reactive (tuned)"] = (Rx(CAP, bb * peak0, None, W=W, g=g, mode="reactive"), bb * peak0)
    return pols, dose, peak0


def simulate_replicate(R0, delay, noise, rng, tuned, eps=None):
    seed = int(np.exp(rng.uniform(np.log(50), np.log(200))))
    P, D = truth(R0, seed, delay, rng)
    y = observe(P, noise, rng)
    nz = NOISES[noise]
    # y is indexed by day of occurrence; fits_for and the reactive policy apply the reporting lag
    Pobs = y / nz["r"]
    if eps is None:
        eps = rng.uniform(-0.2, 0.2)
    beta0 = (R0 / n_i) * (1 + eps); ls0 = np.log(1e-4)
    pols, dose, peak0 = make_policies(D, Pobs, noise, delay, beta0, ls0, tuned)
    out = {}
    for name, (pol, s0) in pols.items():
        pi, E = RC.run_plant(pol, D[:T].astype(float), s0, CAP, T)
        out[name] = RC.kpis(pi, E, s0, dose, CAP)
    return out


def tune(delay, noise, rng, nrep=8):
    """Choose buffers (adaptive, forecast+base-stock) and (W, g, buffer) for the reactive policy on training epidemics."""
    reps = []
    for R0 in (1.4, 1.6, 1.8):
        for _ in range(nrep):
            seed = int(np.exp(rng.uniform(np.log(50), np.log(200))))
            P, D = truth(R0, seed, delay, rng); y = observe(P, noise, rng)
            eps = rng.uniform(-0.2, 0.2)
            Pc = y / NOISES[noise]["r"]; b0 = (R0 / n_i) * (1 + eps)
            fx = (fits_for(Pc, noise, b0, np.log(1e-4), pres_lib("fixed")), fits_for(Pc, noise, b0, np.log(1e-4), pres_lib(delay)))
            reps.append((R0, D, Pc, b0, fx))
    cand_b = (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    def J(builder):
        vals = []
        for R0, D, Pobs, beta0, fx in reps:
            pols, dose, peak0 = make_policies(D, Pobs, noise, delay, beta0, np.log(1e-4), builder, fits=fx)
            name = builder["_name"]
            pol, s0 = pols[name]
            pi, E = RC.run_plant(pol, D[:T].astype(float), s0, CAP, T)
            vals.append(RC.kpis(pi, E, s0, dose, CAP)["J_norm"])
        return float(np.mean(vals))
    base = dict(adaptive=0.05, fbs=0.05, reactive=(7, 0.0, 0.05))
    best = {}
    for key, name in (("adaptive", "adaptive (tuned buffer)"), ("fbs", "forecast + base-stock")):
        bj, bb = np.inf, 0.05
        for b in cand_b:
            t_ = dict(base); t_[key] = b; t_["_name"] = name
            j = J(t_)
            if j < bj: bj, bb = j, b
        best[key] = bb
    bj, bp = np.inf, (7, 0.0, 0.05)
    for W in (3, 5, 7, 10, 14):
        for g in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            for b in cand_b:                       # same buffer choices as the adaptive policy
                t_ = dict(base); t_["reactive"] = (W, g, b); t_["_name"] = "reactive (tuned)"
                j = J(t_)
                if j < bj: bj, bp = j, (W, g, b)
    best["reactive"] = bp
    return best


import pickle


def run_config(delay, noise, nrep, seed_offset):
    """One (delay, noise) configuration: tune on training epidemics, then evaluate the four R0 cells; results are saved to disk."""
    cols = ["unmet", "peak_short_pct", "stockout_days", "excess", "hold", "service", "prod_cv"]
    rng = np.random.default_rng(20261201 + seed_offset)
    tuned = tune(delay, noise, rng)
    print(delay, noise, "tuned:", tuned, flush=True)
    rows, store = [], {}
    for R0 in R0S:
        res = [simulate_replicate(R0, delay, noise, rng, tuned) for _ in range(nrep)]
        store[R0] = res
        for p in POL:
            v = {c: np.array([r[p][c] for r in res], float) for c in cols}
            rows.append([delay, noise, R0, p] + [f"{np.median(v[c]):.4g}" for c in cols] +
                        [f"{np.percentile(v['unmet'],5):.3g}", f"{np.percentile(v['unmet'],95):.3g}", f"{100*np.mean(v['stockout_days']==0):.0f}"])
        print(delay, noise, R0, {p: round(float(np.median([r[p]['unmet'] for r in res])), 4) for p in POL}, flush=True)
    os.makedirs(os.path.join(OUT, "cache"), exist_ok=True)
    pickle.dump(dict(rows=rows, store=store, tuned=tuned), open(os.path.join(OUT, "cache", f"noise_{delay}_{noise}.pkl"), "wb"))


def merge(nrep):
    cols = ["unmet", "peak_short_pct", "stockout_days", "excess", "hold", "service", "prod_cv"]
    rows, tuned_rows, store = [], [], {}
    for delay in ("fixed", "narrow"):
        for noise in ("low", "high"):
            f = os.path.join(OUT, "cache", f"noise_{delay}_{noise}.pkl")
            if not os.path.exists(f):
                continue
            d = pickle.load(open(f, "rb"))
            rows += d["rows"]; t = d["tuned"]
            tuned_rows.append([delay, noise, t["adaptive"], t["fbs"], f"W={t['reactive'][0]}, g={t['reactive'][1]}, b={t['reactive'][2]}"])
            for R0, res in d["store"].items():
                store[(delay, noise, R0)] = res
    M.write_csv(os.path.join(TAB, "tab_noise_study.csv"),
                ["delay", "noise", "R0", "policy"] + [c + "_median" for c in cols] + ["unmet_p05", "unmet_p95", "pct_runs_without_stockout_day"], rows)
    M.write_csv(os.path.join(TAB, "tab_noise_tuned_parameters.csv"), ["delay", "noise", "buffer_adaptive", "buffer_fbs", "reactive_W_g_b"], tuned_rows)
    M.write_csv(os.path.join(TAB, "config_noise.csv"), ["parameter", "value"],
                [["replicates per cell", nrep], ["horizon T", T], ["pi_max", CAP], ["initial stock (untuned)", S0], ["recalibration interval Y", Y_RE],
                 ["noise low", "r=1, lag 0, no overdispersion (epidemic stochasticity only)"], ["noise high", "r=0.5, lag 2 days, NegBin dispersion 20"],
                 ["delay narrow", "d in {2,3,4} with probabilities .25/.5/.25"], ["prior error eps in beta", "U(-0.2, 0.2)"], ["truth seed", "logU(50, 200)"],
                 ["stockout day", "unmet > 1% of the peak daily demand"], ["tuning", "8 training epidemics per R0 in {1.4,1.6,1.8}, objective J/total demand"]])
    # headline table: tuned-buffer anticipating plan vs tuned reactive, in percentages
    def get(d, n, r, p, c):
        return float(np.mean([x[p]["stockout_days"] == 0 for x in store[(d, n, r)]]) * 100) if c == "ok" else float(np.median([x[p][c] for x in store[(d, n, r)]]))
    head = []
    for d, n, r in sorted(store):
        a, b_ = "adaptive (tuned buffer)", "reactive (tuned)"
        ha, hb = get(d, n, r, a, "hold"), get(d, n, r, b_, "hold")
        head.append([d, n, r, f"{get(d, n, r, a, 'ok'):.0f}", f"{get(d, n, r, b_, 'ok'):.0f}", f"{100 * (1 - ha / hb):.0f}"])
    M.write_csv(os.path.join(TAB, "tab_noise_headline.csv"),
                ["delay", "noise", "R0", "pct_runs_no_stockout_adaptive_buffered", "pct_runs_no_stockout_reactive_tuned", "pct_less_stock_adaptive_vs_reactive"], head)
    mpl.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    keys = [(d, n, r) for d in ("fixed", "narrow") for n in ("low", "high") for r in (1.5, 1.9) if (d, n, r) in store]
    fig, axes = plt.subplots(1, len(keys), figsize=(1.9 * len(keys) + 1, 3.8), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        data = [[max(r[p]["unmet"], 1e-5) for r in store[key]] for p in POL[1:]]
        ax.boxplot(data, showfliers=False, widths=0.6, patch_artist=True, boxprops=dict(facecolor="#cfe8e0"))
        ax.set_yscale("log"); ax.set_xticks(range(1, len(POL))); ax.set_xticklabels([p.replace(" (", "\n(").replace(", ", ",\n").replace(" + ", "+\n") for p in POL[1:]], fontsize=5, rotation=70, ha="right")
        ax.set_title(f"{key[0]} delay, {key[1]} noise\n$R_0={key[2]}$", fontsize=7.5); ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel(r"unmet demand $\sum E^-/(Nm)$ (log)")
    fig.savefig(os.path.join(FIG, "noise_study.pdf")); plt.close(fig)
    print("merged", len(rows), "rows")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    nrep = int(os.environ.get("NREP", "40"))
    if "--merge" in sys.argv:
        merge(nrep)
    else:
        delay, noise = sys.argv[1], sys.argv[2]
        run_config(delay, noise, nrep, {"fixed:low": 1, "fixed:high": 2, "narrow:low": 3, "narrow:high": 4}[f"{delay}:{noise}"])
