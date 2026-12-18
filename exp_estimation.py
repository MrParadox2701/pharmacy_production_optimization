"""
exp_estimation.py -- R3: accuracy of the recalibration (estimation accuracy, speed of correction) under noise and delay dispersion.
For each cell the transmission rate is estimated at days 5, 10, 20, 40 from the reported cases (same grid estimator and
penalty as exp_noise, prior error eps ~ U(-20%, 20%)); reported: median |relative error| and the share of runs within 10%.
"""
import os
import numpy as np
import model as M
import exp_noise as Z

OUT = os.environ.get("OUT", "out"); TAB = os.path.join(OUT, "tables")
TS = (5, 10, 20, 40)


def main(nrep=100):
    rng = np.random.default_rng(777)
    rows = []
    for delay in ("fixed", "narrow"):
        for noise in ("low", "high"):
            for R0 in Z.R0S:
                errs = {t: [] for t in TS}; first = []
                for _ in range(nrep):
                    seed = int(np.exp(rng.uniform(np.log(50), np.log(200))))
                    P, D = Z.truth(R0, seed, delay, rng); y = Z.observe(P, noise, rng)
                    Pobs = y / Z.NOISES[noise]["r"]; lag = Z.NOISES[noise]["lag"]
                    beta = R0 / Z.n_i; beta0 = beta * (1 + rng.uniform(-0.2, 0.2))
                    got = None
                    for t in range(5, 61, 5):
                        bi, si = Z.fit(Pobs, max(t - lag + 1, 0), beta0, np.log(1e-4), Z.LIB.O)
                        e = (Z.LIB.betas[bi] - beta) / beta
                        if t in errs: errs[t].append(e)
                        if got is None and abs(e) <= 0.10: got = t
                    first.append(got if got is not None else 99)
                row = [delay, noise, R0]
                for t in TS:
                    v = np.array(errs[t]); row += [f"{100*np.median(np.abs(v)):.1f}", f"{100*np.mean(np.abs(v) <= 0.10):.0f}"]
                row += [f"{np.median(first):.0f}"]
                rows.append(row); print(row, flush=True)
    hdr = ["delay", "noise", "R0"]
    for t in TS: hdr += [f"median_abs_rel_err_pct_day{t}", f"pct_within_10pct_day{t}"]
    hdr += ["median_first_day_within_10pct"]
    M.write_csv(os.path.join(TAB, "tab_estimation_accuracy.csv"), hdr, rows)


if __name__ == "__main__":
    main()
