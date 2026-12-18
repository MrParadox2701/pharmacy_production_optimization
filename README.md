# Code and data for "An Analytical Feedforward Production Policy for Epidemic-Driven Demand in Pharmaceutical Supply Chains"

## Run
    pip install -r requirements.txt        # tested with Python 3.12.3
    python run_all.py                      # all figures and tables, written to out/ (allow 15 minutes)
    python compare_outputs.py              # checks out/tables against reference_tables/

## Where each result comes from
| manuscript | script | output |
|---|---|---|
| Sec. 4.1-4.2, people and drug-side figures, Table 5 (scaling) | exp_baseline.py, exp_scaling.py | tab_baseline_summary, tab_scaling_* |
| Sec. 4.3, MPC benchmark, horizon figures and tables | exp_mpc.py, exp_terminal.py | tab3-tab6, tab_mpc_* |
| Sec. 4.4, miscalibration, naive/adaptive/reactive | exp_robustness.py | tab7-tab11, robustness_* |
| Sec. 4.5, delays, lead times, cost ratio | exp_sweep.py, exp_delay.py, exp_cost_ratio.py | tab_sweep_*, tab_delay_*, tab_cost_ratio_* |
| Sec. 4.6, noise study | exp_noise.py (four settings, then --merge) | tab_noise_* |
| Sec. 4.6, estimation and delivery uncertainty | exp_estimation.py, exp_leadtime.py | tab_estimation_accuracy, tab_leadtime_uncertainty |
| Sec. 4.7, real seasons and sensitivity | exp_realcurve.py, exp_realcurve_sensitivity.py | tab_realcurve_* |

model.py holds the plant, epidemic model, backward-fill and the Section 4.1-4.5 controllers. libfit.py is the trajectory library used for fitting.
File names of the CSV tables follow an earlier numbering of the manuscript.

## Data
data/fluview_nat_201040_202620.csv: CDC ILINet national weighted ILI, epiweeks 201040-202620, from the Delphi Epidata API
(finalised values). The code reads the columns epiweek and wili only. fetch_data.py shows how to download the source again.
Preprocessing is in exp_realcurve.py (load_seasons, daily_proxy): subtract the median of the preceding summer (epiweeks 20-36;
the following summer for the first season), clip at zero, divide by 100, repeat each weekly value over 7 days.
No other data are used.

## Settings
Random seeds are set in the scripts. Controller calibration grids are in exp_noise.py (tune), exp_leadtime.py (tune) and
exp_realcurve.py (BUFFERS, WG, tune). MPC solver settings are in exp_mpc.py (CasADi with IPOPT).
REACTIVE_DATA=daily gives the reactive policy same-day demand; the manuscript uses the default (same data as the other controllers).
