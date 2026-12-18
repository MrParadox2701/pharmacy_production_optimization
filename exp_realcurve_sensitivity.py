"""Section 4.7 sensitivity: the real-season study with buffers limited to 2 peak days and gains to 2."""
import os
import numpy as np
import model as M
import exp_realcurve as R

R.BUFFERS = tuple(b for b in R.BUFFERS if b <= 2.0)
R.WG = [(W, g) for W, g in R.WG if g <= 2.0]


def main():
    os.makedirs(R.TAB, exist_ok=True)
    seasons = R.load_seasons()
    inc = [Y for Y in sorted(seasons) if seasons[Y]["peak"] >= 0.01 and seasons[Y]["weeks"].index(seasons[Y]["peak_week"]) < seasons[Y]["nw"] - 3]
    years = [Y for Y in inc if len([y for y in inc if y < Y]) >= R.K_PRIOR]
    rows = []
    for cr in (0.85, 0.70, 0.60):
        res = [R.evaluate_season(Y, seasons, inc, cr) for Y in years]
        for p in R.POLICIES:
            rows.append([cr, p] + [f"{np.median([r[p][c] for r in res]):.4g}" for c in ("unmet", "stockout_days", "hold")])
        print("done cap", cr, flush=True)
    M.write_csv(os.path.join(R.TAB, "tab_realcurve_sensitivity.csv"),
                ["cap_over_past_peak", "policy", "unmet_median", "stockout_days_median", "hold_median"], rows)


if __name__ == "__main__":
    main()
