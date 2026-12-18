"""run_all.py -- regenerate every figure and table of the manuscript.
Usage:  python run_all.py            (outputs to ./out/figures and ./out/tables)
        python run_all.py --quick    (MPC for the 75k ceiling only)
"""
import subprocess, sys
quick = ["--quick"] if "--quick" in sys.argv else []
steps = [["exp_baseline.py"], ["exp_mpc.py"] + quick, ["exp_robustness.py"],
         ["exp_scaling.py"], ["exp_delay.py"], ["exp_cost_ratio.py"], ["exp_sweep.py"] + quick, ["exp_terminal.py"],
         ["exp_noise.py", "fixed", "low"], ["exp_noise.py", "fixed", "high"], ["exp_noise.py", "narrow", "low"], ["exp_noise.py", "narrow", "high"],
         ["exp_noise.py", "--merge"], ["exp_estimation.py"], ["exp_leadtime.py"], ["exp_realcurve.py"], ["exp_realcurve_sensitivity.py"]]
for s in steps:
    print("==", " ".join(s), flush=True)
    r = subprocess.run([sys.executable] + s)
    if r.returncode:
        sys.exit(r.returncode)
