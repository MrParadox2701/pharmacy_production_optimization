"""
exp_leadtime.py -- R3: uncertain delivery lead times and disruptions.
Truth: stochastic epidemic, fixed presentation delay, low observation noise (exp_noise).  The plant delivers production released on
day s at the pharmacy on day s + n_d + xi_s (n_d = 2 is what the controllers assume).
  none        : xi = 0
  variable    : xi in {-1, 0, +1} with probabilities .25/.5/.25 (delivery takes 1-3 days)
  disruption  : xi = 0, except with probability 0.10 a shipment is delayed by 3 extra days
Controllers: adaptive (buffer 5,000), adaptive with a buffer tuned in the same scenario, reactive (tuned in the same scenario).
"""
import os
import numpy as np
import model as M
import exp_noise as Z
import exp_realcurve as RC

OUT = os.environ.get("OUT", "out"); TAB = os.path.join(OUT, "tables")
LEADS = {"none": ([0], [1.0]), "variable (1-3 days)": ([-1, 0, 1], [0.25, 0.5, 0.25]), "disruption (10% of shipments +3 days)": ([0, 3], [0.9, 0.1])}
N, m, n_d, T, CAP = Z.N, Z.m, Z.n_d, Z.T, Z.CAP


def run_plant_var(policy, patients, s0, seed, lead):
    xi, pr = LEADS[lead]
    rng = np.random.default_rng(seed)           # same seed = same delays for every controller
    arr = np.zeros(T + 20)
    Pr, Ph = 0.0, s0
    pis, E = [], [Ph]
    for t in range(T):
        in_transit = float(arr[t:].sum())
        obs = dict(Ph=Ph, Pr=Pr, pipe=in_transit, dose_today=m * patients[t])
        u = float(np.clip(policy.act(t, obs), 0.0, CAP)); pis.append(u)
        k = int(rng.choice(xi, p=pr)); arr[max(t + 1, t + n_d + k)] += u        # arrives in step t + n_d + xi (at the earliest next step)
        treat = min(Pr, Ph / m)
        Pr_n = Pr + patients[t] - treat
        Ph_n = Ph + arr[t] - min(m * Pr, Ph)
        Pr, Ph = Pr_n, Ph_n
        E.append(Ph - m * Pr)
    return np.array(pis), np.array(E)


def replicate(R0, lead, rng, tuned):
    seed = int(np.exp(rng.uniform(np.log(50), np.log(200))))
    P, D = Z.truth(R0, seed, "fixed", rng); y = Z.observe(P, "low", rng)
    beta0 = (R0 / Z.n_i) * (1 + rng.uniform(-0.2, 0.2))
    pols, dose, peak0 = Z.make_policies(D, y, "low", "fixed", beta0, np.log(1e-4), tuned)
    delay_seed = int(rng.integers(1 << 30))
    out = {}
    for name in ("adaptive", "adaptive (tuned buffer)", "reactive (tuned)"):
        pol, s0 = pols[name]
        pi, E = run_plant_var(pol, D[:T].astype(float), s0, delay_seed, lead)
        out[name] = RC.kpis(pi, E, s0, dose, CAP)
    return out


def tune(R0s, lead, rng):
    """tune the buffer (adaptive) and (W, g, b) (reactive) on training epidemics under the same lead-time scenario"""
    train = []
    for R0 in (1.4, 1.6, 1.8, 1.9):
        for _ in range(6):
            seed = int(np.exp(rng.uniform(np.log(50), np.log(200))))
            P, D = Z.truth(R0, seed, "fixed", rng); y = Z.observe(P, "low", rng)
            b0 = (R0 / Z.n_i) * (1 + rng.uniform(-0.2, 0.2))
            fx = (Z.fits_for(y, "low", b0, np.log(1e-4), Z.pres_lib("fixed")), Z.fits_for(y, "low", b0, np.log(1e-4), Z.pres_lib("fixed")))
            train.append((D, y, b0, rng.integers(1 << 30), fx))
    def J(prm, name):
        v = []
        for D, y, b0, sd, fx in train:
            pols, dose, peak0 = Z.make_policies(D, y, "low", "fixed", b0, np.log(1e-4), prm, fits=fx)
            pol, s0 = pols[name]
            pi, E = run_plant_var(pol, D[:T].astype(float), s0, sd, lead)
            v.append(RC.kpis(pi, E, s0, dose, CAP)["J_norm"])
        return float(np.mean(v))
    base = dict(adaptive=0.05, fbs=0.05, reactive=(7, 0.0, 0.05))
    best = dict(base)
    bj = np.inf
    for b in (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        j = J({**base, "adaptive": b}, "adaptive (tuned buffer)")
        if j < bj: bj, best["adaptive"] = j, b
    bj = np.inf
    for W in (3, 7, 14):
        for g in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
            for b in (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):   # same buffer choices as the adaptive policy
                j = J({**base, "reactive": (W, g, b)}, "reactive (tuned)")
                if j < bj: bj, best["reactive"] = j, (W, g, b)
    return best


def main(nrep=30):
    rng = np.random.default_rng(4242)
    rows = []
    for lead in LEADS:
        tuned = tune(None, lead, rng)
        print(lead, "tuned", tuned, flush=True)
        for R0 in (1.5, 1.9):
            res = [replicate(R0, lead, rng, tuned) for _ in range(nrep)]
            for p in ("adaptive", "adaptive (tuned buffer)", "reactive (tuned)"):
                v = {c: np.array([r[p][c] for r in res], float) for c in ("unmet", "peak_short_pct", "stockout_days", "excess", "hold")}
                rows.append([lead, R0, p, f"{np.median(v['unmet']):.4f}", f"{np.percentile(v['unmet'], 90):.4f}", f"{np.median(v['peak_short_pct']):.1f}",
                             f"{np.median(v['stockout_days']):.0f}", f"{np.median(v['excess']):.3f}", f"{np.median(v['hold']):.3f}", f"{tuned['adaptive'] if p=='adaptive (tuned buffer)' else ''}"])
            print(lead, R0, [(r[2], r[3]) for r in rows[-3:]], flush=True)
    M.write_csv(os.path.join(TAB, "tab_leadtime_uncertainty.csv"),
                ["delivery scenario", "R0", "policy", "unmet_median", "unmet_p90", "peak_shortage_pct_median", "stockout_days_median", "excess_above_buffer_median", "total_holding_median", "tuned_buffer_x_peak"], rows)


if __name__ == "__main__":
    main()
