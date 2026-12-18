"""
model.py -- single source of truth for the epidemic-driven drug supply chain.

Everything the experiments share lives here: the Config (all parameters), the plant
(explicit Euler, dt = 1 day, hard min), the epidemic/requirement helpers, the
backward-fill planner (Theorem 1), the controllers (reactive, naive/adaptive
feedforward), the beta estimator, the closed-loop runner and the metrics.

Plant (dt = 1 day):
    S_{t+1}   = S_t - L_t,           L_t = beta * S_t * sum_j I_{j,t} / N
    I_{1,t+1} = L_t,                 I_{j,t+1} = I_{j-1,t}
    Pr_{t+1}  = Pr_t + rho * I_{n_i,t} - tau_t,      tau_t = min(Pr_t, Ph_t/m)
    R_{t+1}   = R_t + tau_t + (1 - rho) * I_{n_i,t}
    pipe_{0,t+1} = pi_t,  pipe_{j,t+1} = pipe_{j-1,t}        (n_d stages; Inv = pipe_0, Wh = pipe_{-1})
    Ph_{t+1}  = Ph_t + pipe_{-1,t} - min(m * Pr_t, Ph_t)
With n_d = 2 this is exactly Inv_{t+1} = pi_t, Wh_{t+1} = Inv_t, Ph_{t+1} = Ph_t + Wh_t - ...
A decision pi_s (ready-to-ship drug released at the factory; production and QA release are not modelled)
reaches the pharmacy state at s + n_d + 1.

Conventions
  * Drug-side quantities are normalised by N*m, population quantities by N.
  * E_t = Ph_t - m*Pr_t (excess if > 0, unmet demand if < 0).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    # epidemic
    N: float = 1_000_000.0
    R0: float = 1.5                  # beta = R0 / n_i unless beta_fixed is given
    n_i: int = 3                     # infectious stages (= infection-to-demand delay, days)
    seed: float = 100.0              # initial infectious seed in stage 1
    # supply chain
    n_d: int = 2                     # delivery lead time from ready-to-ship stock to the pharmacy (days)
    rho: float = 0.3                 # prescription fraction
    m: float = 10.0                  # drug units per prescribed patient
    pi_max: float = 75_000.0         # production ceiling (units/day)
    s0: float = 0.0                  # initial pharmacy stock Ph(0)  (safety stock)
    # horizon
    T: int = 60                      # simulation horizon (days)
    # cost weights (Eq. 10)
    c_s: float = 100.0
    c_h: float = 1.0
    c_T: float = 100.0
    # controllers
    w_avg: int = 7                   # reactive: moving-average window
    Y: int = 5                       # adaptive: recalibration interval (days)
    tol: float = 1.0                 # units; shortage below this is not a stockout
    # estimator search range
    beta_lo: float = 0.2
    beta_hi: float = 1.2
    beta_step: float = 0.005
    beta_fixed: Optional[float] = None
    check_k: bool = True              # False only to illustrate the k <= 0 regimes (no trigger stage exists)

    def __post_init__(self):
        if self.check_k and not (1 <= self.n_i - self.n_d):
            raise ValueError("need n_d < n_i (k = n_i - n_d >= 1)")

    @property
    def beta(self) -> float:
        return self.beta_fixed if self.beta_fixed is not None else self.R0 / self.n_i

    @property
    def k(self) -> int:
        return self.n_i - self.n_d

    @property
    def NM(self) -> float:
        return self.N * self.m

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


N_DEFAULT = Config().N
# Presets that reproduce the manuscript
CFG_MAIN = Config()                                              # Sections 5.1-5.3 (T=60, Ph0=0)
CFG_ROBUST = Config(T=120, s0=0.005 * N_DEFAULT)                 # Section 5.4 (T=120, Ph0=5000)
SCENARIOS = [("Baseline", 1.3), ("Baseline", 1.5), ("Surge", 1.7), ("Surge", 1.9)]
EPS = [-0.20, -0.10, 0.10, 0.20]
Y_SWEEP = [1, 2, 3, 5, 7, 10, 15]
CAPS_VAL = [90_000, 80_000, 75_000, 65_000, 55_000, 50_000]


# ----------------------------------------------------------------------------
# Plant
# ----------------------------------------------------------------------------
def init_state(cfg: Config) -> dict:
    I = np.zeros(cfg.n_i)
    I[0] = cfg.seed
    return dict(S=cfg.N - cfg.seed, I=I, Pr=0.0, R=0.0, pipe=np.zeros(cfg.n_d), Ph=cfg.s0)


def step(x: dict, u: float, cfg: Config, beta: Optional[float] = None) -> dict:
    b = cfg.beta if beta is None else beta
    S, I, Pr, R, pipe, Ph = x["S"], x["I"], x["Pr"], x["R"], x["pipe"], x["Ph"]
    new_inf = b * S * I.sum() / cfg.N
    treat = min(Pr, Ph / cfg.m)                                  # hard min
    I_n = np.empty(cfg.n_i)
    I_n[0] = new_inf
    I_n[1:] = I[:-1]
    pipe_n = np.empty(cfg.n_d)
    pipe_n[0] = u
    pipe_n[1:] = pipe[:-1]
    return dict(S=S - new_inf, I=I_n, Pr=Pr + cfg.rho * I[-1] - treat,
                R=R + treat + (1 - cfg.rho) * I[-1], pipe=pipe_n,
                Ph=Ph + pipe[-1] - min(cfg.m * Pr, Ph))


def _record(x: dict, rec: dict):
    rec["S"].append(x["S"]); rec["R"].append(x["R"]); rec["Pr"].append(x["Pr"])
    rec["Ph"].append(x["Ph"]); rec["I"].append(x["I"].copy()); rec["pipe"].append(x["pipe"].copy())


def _pack(rec: dict) -> dict:
    out = {key: np.array(v) for key, v in rec.items()}
    out["Inv"] = out["pipe"][:, 0]
    out["Wh"] = out["pipe"][:, -1]
    out["popsum"] = out["S"] + out["I"].sum(axis=1) + out["Pr"] + out["R"]
    return out


def simulate(cfg: Config, pi, beta: Optional[float] = None) -> dict:
    """Open-loop run for a production array pi[0..T-1]; arrays have length T+1."""
    x = init_state(cfg)
    rec = {key: [] for key in ("S", "R", "Pr", "Ph", "I", "pipe")}
    _record(x, rec)
    for t in range(cfg.T):
        x = step(x, pi[t], cfg, beta)
        _record(x, rec)
    return _pack(rec)


# ----------------------------------------------------------------------------
# Epidemic and requirement (the drug side does not feed back into the epidemic, M2)
# ----------------------------------------------------------------------------
_epi_cache: dict = {}


def epidemic_I(cfg: Config, beta: Optional[float] = None, T: Optional[int] = None,
               cache: bool = True) -> np.ndarray:
    """Infectious-stage trajectory I_{j,t}, t = 0..T, shape (T+1, n_i)."""
    b = cfg.beta if beta is None else float(beta)
    T = cfg.T if T is None else int(T)
    key = (round(float(b), 12), cfg.N, cfg.n_i, cfg.seed, T)
    if cache and key in _epi_cache:
        return _epi_cache[key]
    S = cfg.N - cfg.seed
    I = np.zeros(cfg.n_i)
    I[0] = cfg.seed
    H = [I.copy()]
    for _ in range(T):
        new_inf = b * S * I.sum() / cfg.N
        S -= new_inf
        I = np.concatenate([[new_inf], I[:-1]])
        H.append(I.copy())
    H = np.array(H)
    if cache:
        _epi_cache[key] = H
    return H


def requirement(cfg: Config, beta: Optional[float] = None, T: Optional[int] = None) -> np.ndarray:
    """rho*m*I_k(s), s = 0..T-1: the unconstrained feedforward production law (Eq. 12)."""
    T = cfg.T if T is None else int(T)
    return cfg.rho * cfg.m * epidemic_I(cfg, beta, T)[:T, cfg.k - 1]


def cum_requirement(cfg: Config, beta: Optional[float] = None, T: Optional[int] = None) -> np.ndarray:
    return np.cumsum(requirement(cfg, beta, T))


def completion_day(cfg: Config, beta: Optional[float] = None, frac: float = 0.999,
                   Tmax: int = 6000) -> int:
    """First day by which `frac` of the full (T -> infinity) requirement has been generated."""
    r = requirement(cfg, beta, Tmax)
    c = np.cumsum(r) / r.sum()
    return int(np.argmax(c >= frac))


def covered_fraction(cfg: Config, beta: Optional[float] = None, T: Optional[int] = None,
                     Tmax: int = 6000) -> float:
    """Share of the full-epidemic requirement generated within the horizon T."""
    T = cfg.T if T is None else int(T)
    r = requirement(cfg, beta, Tmax)
    return float(r[:T].sum() / r.sum())


# ----------------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------------
def backward_fill(L, cap: float) -> np.ndarray:
    """Latest feasible schedule (Theorem 1): C(T)=L(T), C(s)=max(L(s), C(s+1)-cap); pi=diff C."""
    C = np.zeros(len(L))
    C[-1] = L[-1]
    for s in range(len(L) - 2, -1, -1):
        C[s] = max(L[s], C[s + 1] - cap)
    return np.diff(np.concatenate([[0.0], C]))


def make_plan(cfg: Config, Lhat, t0: int, Rprod: float) -> np.ndarray:
    """
    Re-plan days t0..T-1 given the believed cumulative requirement Lhat and the cumulative
    production Rprod already carried out (adaptive controller, Section 4.13).
      backward: Rb(T-1) = max(L, Rprod);  Rb(s) = max(L(s), Rb(s+1) - pi_max, Rprod)
      forward : pi_s = min(pi_max, max(0, Rb(s) - cumulative production so far))
    """
    T, cap = cfg.T, cfg.pi_max
    Rb = np.empty(T)
    Rb[T - 1] = max(Lhat[T - 1], Rprod)
    for s in range(T - 2, t0 - 1, -1):
        Rb[s] = max(Lhat[s], Rb[s + 1] - cap, Rprod)
    plan = np.zeros(T)
    Rc = Rprod
    for s in range(t0, T):
        plan[s] = min(cap, max(0.0, Rb[s] - Rc))
        Rc += plan[s]
    return plan


def window_quantities(cfg: Config, cap: Optional[float] = None, beta: Optional[float] = None) -> dict:
    """Anticipation window W = [s_a, u*] and the predicted MPC horizon H_min = |W| + n_d."""
    cap = cfg.pi_max if cap is None else cap
    free = requirement(cfg, beta)
    L = np.cumsum(free)
    pi = backward_fill(L, cap)
    C = np.cumsum(pi)
    over = np.where(free > cap)[0]
    out = dict(free=free, L=L, pi=pi, C=C, cap=cap, n_sat=int((pi >= cap - 1e-6).sum()))
    if len(over) == 0:                       # ceiling never binds: no anticipation window
        out.update(s_a=None, u_star=None, W=0, H_min=None)
        return out
    s_a = int(np.where(C > L + 1e-6)[0].min())
    u_star = int(over.max())
    out.update(s_a=s_a, u_star=u_star, W=u_star - s_a + 1, H_min=u_star - s_a + 1 + cfg.n_d)
    return out


def feasibility(cfg: Config, beta: Optional[float] = None, cap: Optional[float] = None) -> dict:
    """pi_feas = max_s L(s)/(s+1) (Eq. 15), slack sigma = pi_max / pi_feas, peak requirement."""
    cap = cfg.pi_max if cap is None else cap
    req = requirement(cfg, beta)
    L = np.cumsum(req)
    pi_feas = max(L[s] / (s + 1) for s in range(cfg.T))
    return dict(beta=cfg.beta if beta is None else beta, peak_req=float(req.max()),
                peak_day=int(req.argmax()), pi_feas=float(pi_feas), slack=cap / pi_feas,
                cap_over_peak=cap / req.max(), feasible=bool(cap >= pi_feas - 1e-9),
                total_req=float(L[-1]))


# ----------------------------------------------------------------------------
# Beta estimator (controller's internal model: known N, seed, n_i, rho, m, n_d)
# ----------------------------------------------------------------------------
class BetaEstimator:
    """Least squares on diagnosed cases I_{n_i}(u), u <= t: grid search + local refinement."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.grid = np.arange(cfg.beta_lo, cfg.beta_hi + 1e-12, cfg.beta_step)
        self.grid_I = np.array([epidemic_I(cfg, b)[:, cfg.n_i - 1] for b in self.grid])

    def __call__(self, obs, t: int) -> float:
        cfg = self.cfg
        obs = np.asarray(obs[: t + 1])
        err = ((self.grid_I[:, : t + 1] - obs) ** 2).sum(axis=1)
        b0 = self.grid[int(np.argmin(err))]
        resid = lambda b: epidemic_I(cfg, b[0], cache=False)[: t + 1, cfg.n_i - 1] - obs
        sol = least_squares(resid, x0=[b0], bounds=(cfg.beta_lo, cfg.beta_hi),
                            xtol=1e-15, ftol=1e-15, gtol=1e-15)
        return float(sol.x[0])


_est_cache: dict = {}


def get_estimator(cfg: Config) -> BetaEstimator:
    key = (cfg.N, cfg.n_i, cfg.seed, cfg.T, cfg.beta_lo, cfg.beta_hi, cfg.beta_step)
    if key not in _est_cache:
        _est_cache[key] = BetaEstimator(cfg)
    return _est_cache[key]


# ----------------------------------------------------------------------------
# Controllers
# ----------------------------------------------------------------------------
class PlanPolicy:
    """Naive (Y=None) and adaptive (Y = days between recalibrations) feedforward."""

    def __init__(self, cfg: Config, beta_hat0: float, Y: Optional[int] = None):
        self.cfg, self.beta_hat, self.Y = cfg, beta_hat0, Y
        self.plan = make_plan(cfg, cum_requirement(cfg, beta_hat0), 0, 0.0)
        self.Rprod, self.obs, self.beta_trace = 0.0, [], []

    def act(self, t: int, obs: dict) -> float:
        cfg = self.cfg
        self.obs.append(obs["I_diag"])
        if self.Y is not None and t >= cfg.n_i and t % self.Y == 0:   # first informative case: u = n_i
            self.beta_hat = get_estimator(cfg)(self.obs, t)
            self.plan = make_plan(cfg, cum_requirement(cfg, self.beta_hat), t, self.Rprod)
        self.beta_trace.append(self.beta_hat)
        u = float(self.plan[t])
        self.Rprod += u
        return u


class Reactive:
    """Order-up-to (base-stock) policy with a moving-average demand estimate."""

    def __init__(self, cfg: Config):
        self.cfg, self.d = cfg, []

    def act(self, t: int, obs: dict) -> float:
        cfg = self.cfg
        self.d.append(obs["demand"])
        d_hat = float(np.mean(self.d[-cfg.w_avg:]))
        S_t = (cfg.n_d + 1) * d_hat + cfg.s0
        IP = obs["Ph"] + obs["pipe_sum"] - cfg.m * obs["Pr"]
        return float(min(cfg.pi_max, max(0.0, S_t - IP)))


# ----------------------------------------------------------------------------
# Closed loop
# ----------------------------------------------------------------------------
def run(cfg: Config, policy, beta_true: Optional[float] = None, obs_fn=None) -> dict:
    """Closed-loop run. obs_fn(x, t) may replace the noiseless observation (hook for the observation layer)."""
    x = init_state(cfg)
    rec = {key: [] for key in ("S", "R", "Pr", "Ph", "I", "pipe")}
    _record(x, rec)
    pis = []
    for t in range(cfg.T):
        obs = dict(I_diag=x["I"][-1], demand=cfg.rho * cfg.m * x["I"][-1], Ph=x["Ph"],
                   pipe_sum=float(x["pipe"].sum()), Pr=x["Pr"])
        if obs_fn is not None:
            obs = obs_fn(x, t, obs)
        u = policy.act(t, obs)
        assert -1e-9 <= u <= cfg.pi_max + 1e-9, "production outside [0, pi_max]"
        pis.append(u)
        x = step(x, u, cfg, beta_true)
        _record(x, rec)
    out = _pack(rec)
    out["pi"] = np.array(pis)
    out["I3"] = out["I"][:, -1]
    out["beta_trace"] = np.array(getattr(policy, "beta_trace", []))
    return out


# ----------------------------------------------------------------------------
# Metrics (all computed on the exact trajectories)
# ----------------------------------------------------------------------------
def metrics(cfg: Config, rec: dict, pi=None) -> dict:
    """
    unmet      : sum_{t<T} E^-_t / (Nm)            (normalised dose-days)
    excess     : sum_{t<T} (E_t - s0)^+ / (Nm)     (excess above the safety stock)
    J          : Eq. (10) / (Nm), c_s E^- + c_h E^+ for t<T plus c_T E^-_T
    *_all      : raw drug units, sums over t = 0..T inclusive (MPC-sweep convention, Tables 3-6)
    """
    pi = rec.get("pi") if pi is None else pi
    E = rec["Ph"] - cfg.m * rec["Pr"]
    Em, Ep = np.maximum(-E, 0.0), np.maximum(E, 0.0)
    Eb = np.maximum(E - cfg.s0, 0.0)
    D = cfg.rho * cfg.m * rec["I"][: cfg.T, -1].sum()          # total dose demand over the horizon
    J = (cfg.c_s * Em[:-1] + cfg.c_h * Ep[:-1]).sum() + cfg.c_T * Em[-1]
    bad = np.where(Em > cfg.tol)[0]
    so_days = int((Em[:-1] > cfg.tol).sum())
    out = dict(
        unmet=Em[:-1].sum() / cfg.NM, peak_short=Em.max() / cfg.NM, stockout_days=so_days,
        first_stockout=int(bad.min()) if len(bad) else -1,
        mean_delay=Em[:-1].sum() / D, unserved_frac=Em[-1] / D,
        excess=Eb[:-1].sum() / cfg.NM, peak_excess=Eb.max() / cfg.NM,
        final_net_inv=(E[-1] - cfg.s0) / cfg.NM,
        J=J / cfg.NM, E=E,
        # raw-unit conventions used by the MPC sweep tables
        J_raw=J, short_all=Em.sum(), excess_all=Ep.sum(), peak_short_raw=Em.max(),
        peak_ph=float(rec["Ph"].max()), total_demand=D,
    )
    if pi is not None:
        d_daily = cfg.rho * cfg.m * rec["I"][: cfg.T, -1]
        out.update(
            prod_error=(pi.sum() - D) / cfg.NM, total_prod=float(pi.sum()),
            fill_rate=1.0 - Em[-1] / D, service_level=1.0 - so_days / cfg.T,
            prod_cv=float(np.std(pi) / np.mean(pi)) if np.mean(pi) > 0 else float("nan"),
            bullwhip=float(np.var(pi) / np.var(d_daily)) if np.var(d_daily) > 0 else float("nan"),
            peak_ph_frac_req=float(rec["Ph"].max() / D),
        )
    return out


def identity_error(cfg: Config, rec: dict, pi, L) -> float:
    """max_t |E_t - s0 - (C - L)(t - n_d - 1)| : Proposition 2 / Eq. (20), t = n_d+1..T."""
    E = rec["Ph"] - cfg.m * rec["Pr"]
    C = np.cumsum(pi)
    lag = cfg.n_d + 1
    return max(abs(E[t] - cfg.s0 - (C[t - lag] - L[t - lag])) for t in range(lag, cfg.T + 1))


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------
def write_csv(path: str, header, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def config_rows(cfg: Config, name: str):
    """Parameter table as (config, parameter, value) rows -> scenario / initial-condition table."""
    skip = {"beta_lo", "beta_hi", "beta_step", "beta_fixed"}
    rows = [(name, f, getattr(cfg, f)) for f in cfg.__dataclass_fields__ if f not in skip]
    rows.append((name, "beta", cfg.beta))
    rows.append((name, "k = n_i - n_d", cfg.k))
    return rows
