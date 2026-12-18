# Code and data for "An Analytical Feedforward Production Policy for Epidemic-Driven Demand in Pharmaceutical Supply Chains"

This package regenerates every table and figure of the manuscript (except the schematic in Figure 1) from the code and data in this folder.

## Contents

| Path | What it is |
|---|---|
| `model.py`, `libfit.py` | Plant, epidemic model, backward-fill and the Section 4.1–4.5 controllers; library used to fit the epidemic to reports |
| `exp_*.py` | One script per study (see [Scripts](#scripts)) |
| `run_all.py` | Runs every script in order |
| `data/fluview_nat_201040_202620.csv` | Input data for Section 4.7 (see [Data](#data)) |
| `fetch_data.py` | Downloads the source data again |
| `requirements.txt` | Pinned software versions |
| `out/` | Output of a run: `out/tables/` (44 files) and `out/figures/` (17 PDFs) |
| `reference_tables/` | The 44 tables used in the manuscript |
| `compare_outputs.py` | Compares `out/tables/` with `reference_tables/` |

## Run

```
pip install -r requirements.txt        # tested with Python 3.12.3
python run_all.py                      # writes out/  (about 15 minutes on one core)
python compare_outputs.py              # expected: "44 tables checked; 0 differ"
```

## Manuscript tables → files in `out/tables/`

The manuscript has 26 tables. Tables 1–4 are typed in the manuscript. Tables 5–26 are generated, and a generated table is often a selection of the rows or columns of its file. The 44 files are all listed in this section or in the next two.

| Table | Content | File | Script | Notes |
|---|---|---|---|---|
| 1 | Model parameters | typed | – | The values used are recorded in `config_*.csv` (see [Run records](#files-without-a-manuscript-table)) |
| 2 | Assumptions and what happens when relaxed | typed | – | Numbers quoted there come from Tables 20, 22–25 |
| 3 | Notation | typed | – | |
| 4 | Timing convention | typed | – | |
| 5 | Effect of ρ at a fixed ceiling | `tab_scaling_rho.csv` | `exp_scaling.py` | `tab_scaling_m.csv` gives the same for m |
| 6 | MPC trajectories by horizon | `tab4_mpc_structure.csv` | `exp_mpc.py` | |
| 7 | MPC horizon sweep | `tab3_mpc_sweep.csv` | `exp_mpc.py` | |
| 8 | Predicted H_min, H₀ and H* for six ceilings | `tab5_horizon_formula.csv` | `exp_mpc.py` | |
| 9 | Zero-shortage horizon by terminal treatment | `tab_mpc_terminal_H0.csv` | `exp_terminal.py` | Full sweep behind it: `tab_mpc_terminal.csv` |
| 10 | MPC against backward-fill, smoothing parameter δ | `tab6_mpc_smoothing.csv` | `exp_mpc.py` | |
| 11 | Epidemic scenarios of the robustness study | `tab7_scenarios.csv` | `exp_robustness.py` | |
| 12 | Performance indicators for the same controllers | `robustness_metrics_full.csv` | `exp_robustness.py` | Rows R0 = 1.5 and 1.9; the variance ratio is the column `bullwhip` |
| 13 | Naive and adaptive feedforward under a belief error | `tab8_naive_adaptive.csv` | `exp_robustness.py` | |
| 14 | Believed requirement relative to the true one | `tab9_belief_requirement.csv` | `exp_robustness.py` | |
| 15 | Epidemic length and share of requirement in each horizon | `tab_horizon_check.csv` | `exp_robustness.py` | |
| 16 | Untuned reactive policy against the adaptive controller | `tab10_reactive_vs_adaptive.csv` | `exp_robustness.py` | |
| 17 | Recalibration interval Y | `tab11_Y_sweep.csv` | `exp_robustness.py` | All metrics: `robustness_Y_sweep_full.csv` |
| 18 | Sweep over n_i and n_d | `tab_sweep_ni_nd.csv` | `exp_sweep.py` | |
| 19 | Regimes k ≤ 0 | `tab_sweep_regimes_k_le_0.csv` | `exp_sweep.py` | |
| 20 | Effect of the delay distribution | `tab_delay_dispersion.csv` | `exp_delay.py` | The literature distribution: `tab_delay_pmf_literature.csv` |
| 21 | MPC outcome against the cost ratio | `tab_cost_ratio_sweep.csv` | `exp_cost_ratio.py` | Ten of the 14 ratios are shown; the threshold r* is in `tab_cost_ratio_threshold.csv` |
| 22 | Controlled noise study, high noise | `tab_noise_study.csv` | `exp_noise.py` | Rows with noise = high and R0 = 1.5 or 1.9. The selected buffers, windows and gains are in `tab_noise_tuned_parameters.csv` |
| 23 | Main comparison: plan against tuned reactive rule | `tab_noise_headline.csv` | `exp_noise.py` | Rows delay = fixed, noise = high; the file also has the other three settings |
| 24 | Accuracy of the estimated transmission rate | `tab_estimation_accuracy.csv` | `exp_estimation.py` | Rows R0 = 1.5 |
| 25 | Delivery-time uncertainty | `tab_leadtime_uncertainty.csv` | `exp_leadtime.py` | Rows R0 = 1.9 |
| 26 | Real influenza seasons | `tab_realcurve_summary.csv` | `exp_realcurve.py` | The text also quotes `tab_realcurve_sensitivity.csv` (small search grids) |

## Manuscript figures → files in `out/figures/`

The manuscript has 18 figures. Figure 1 is a drawing and is not produced by the code.

| Figure | Content | File | Script |
|---|---|---|---|
| 1 | Dynamical system (schematic) | not produced | – |
| 2 | Delay distributions and their effect | `delay_dispersion.pdf` | `exp_delay.py` |
| 3 | People-side simulation | `people.pdf` | `exp_baseline.py` |
| 4 | Unconstrained drug-side simulation | `unconstrained_drug.pdf` | `exp_baseline.py` |
| 5 | Constrained drug-side simulation | `constrained_drug.pdf` | `exp_baseline.py` |
| 6 | MPC horizon sweep | `mpc_horizon_sweep.pdf` | `exp_mpc.py` |
| 7 | MPC horizon trajectories | `mpc_horizon_trajectories.pdf` | `exp_mpc.py` |
| 8 | MPC horizon formula | `mpc_horizon_formula.pdf` | `exp_mpc.py` |
| 9 | Naive against adaptive feedforward | `robust_naive_vs_adaptive.pdf` | `exp_robustness.py` |
| 10 | Trajectories, R0 = 1.5 | `robust_trajectories_R0_1.5.pdf` | `exp_robustness.py` |
| 11 | Trajectories, R0 = 1.9 | `robust_trajectories_R0_1.9.pdf` | `exp_robustness.py` |
| 12 | Naive and adaptive against the untuned reactive policy | `robust_vs_reactive.pdf` | `exp_robustness.py` |
| 13 | Recalibration interval Y | `robust_Y_sensitivity.pdf` | `exp_robustness.py` |
| 14 | Sweep over n_i and n_d | `sweep_ni_nd.pdf` | `exp_sweep.py` |
| 15 | Cost-ratio threshold | `cost_ratio_threshold.pdf` | `exp_cost_ratio.py` |
| 16 | Noise study, unmet demand by controller | `noise_study.pdf` | `exp_noise.py` |
| 17 | Real seasons, unmet demand per season | `realcurve_multi_season.pdf` | `exp_realcurve.py` |
| 18 | Real season 2025–26 | `realcurve_case_study.pdf` | `exp_realcurve.py` |

The people-side trajectories are identical with and without the ceiling (the epidemic does not depend on supply, Section 4.2), so Figure 3 is written once, as `unconstrained_people.pdf`. `python exp_baseline.py --all` also writes the identical `constrained_people.pdf`.

## Files without a manuscript table

These files hold numbers quoted in the text, per-run detail, or the settings of a run.

| File | Used for | Script |
|---|---|---|
| `tab_baseline_summary.csv` | Numbers in Sections 4.1 and 4.2 (peaks, stocks, round-off errors, truncation shortages) | `exp_baseline.py` |
| `tab_mpc_vs_bf_sec534.csv` | Section 4.3.4 (MPC against backward-fill) | `exp_mpc.py` |
| `tab_mpc_identities.csv` | Section 4.3.3 (identity error 2.2 × 10⁻¹⁰) | `exp_mpc.py` |
| `text_claims_sec54.csv` | Section 4.4 (first stockout days, reactive ceiling days, and similar) | `exp_robustness.py` |
| `robustness_sanity.txt` | Section 4.4.2 (inventory identity checked on all runs) | `exp_robustness.py` |
| `tab_scaling_invariance.csv` | Proposition 3 (numerical check of the scale invariance) | `exp_scaling.py` |
| `tab_realcurve_by_season.csv` | Figure 17 and the season counts in Section 4.7 (values per season) | `exp_realcurve.py` |
| `tab_realcurve_seasons.csv` | Section 4.7 (season list, baseline, fitted R0, inclusion) | `exp_realcurve.py` |
| `tab_realcurve_facts.csv` | Section 4.7 (8 of 11 seasons, fitted R0 range) | `exp_realcurve.py` |
| `config_baseline.csv`, `config_mpc.csv`, `config_robustness.csv`, `config_sweep.csv`, `config_delay.csv`, `config_noise.csv` | Settings used by each study (Table 1 and Section 4.6.1) | the script of the same name |

The labels inside a few of these files (for example `5.1 I1/N peak value` in `tab_baseline_summary.csv`) still use the section numbers of an earlier draft; "5.x" there means Section 4.x of the manuscript.

## Scripts

| Script | Manuscript sections | Run it alone with |
|---|---|---|
| `exp_baseline.py` | 4.1, 4.2 | `python exp_baseline.py` |
| `exp_mpc.py`, `exp_terminal.py` | 4.3 | `python exp_mpc.py` (`--quick` runs one ceiling) |
| `exp_robustness.py` | 4.4 | `python exp_robustness.py` |
| `exp_sweep.py`, `exp_delay.py`, `exp_cost_ratio.py`, `exp_scaling.py` | 4.5 | one script each |
| `exp_noise.py` | 4.6.1–4.6.2 | four settings, then `--merge`: `python exp_noise.py fixed low` … `python exp_noise.py --merge` |
| `exp_estimation.py`, `exp_leadtime.py` | 4.6.3, 4.6.4 | one script each |
| `exp_realcurve.py`, `exp_realcurve_sensitivity.py` | 4.7 | one script each |

## Data

`data/fluview_nat_201040_202620.csv` is the file used in the analysis: CDC ILINet national weighted influenza-like illness (wILI), epiweeks 201040–202620, from the Delphi Epidata API (finalised values), retrieved on 30 November 2026. The code reads the columns `epiweek` and `wili` only. `fetch_data.py` downloads the source again into a separate file; the source revises past weeks, so a new download may differ slightly.

Preprocessing is in `exp_realcurve.py` (`load_seasons`, `daily_proxy`):

1. A season runs from epiweek 40 to epiweek 20 of the next year.
2. Subtract the median wILI of the preceding summer (epiweeks 20–36; the following summer for the first season), clip at zero, and divide by 100.
3. Hold each weekly value constant over its seven days.

No other data are used.

## Settings

- **Random seeds** are fixed in the scripts.
- **Calibration grids** are in `exp_noise.py` and `exp_leadtime.py` (function `tune`) and in `exp_realcurve.py` (`BUFFERS`, `WG`, `tune`).
- **MPC solver:** CasADi with IPOPT, settings in `exp_mpc.py`.
- **Reactive data:** `REACTIVE_DATA=daily` gives the reactive rule same-day demand. The manuscript uses the default, in which it receives the same data as the other controllers.
