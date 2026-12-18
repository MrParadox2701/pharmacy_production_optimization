"""
exp_terminal.py -- R3: does a terminal cost or a terminal constraint change the horizon an MPC controller needs?

For the baseline case (pi_max = 75,000; H_min = |W| + n_d = 19) the MPC is solved for horizons H = 10..22 with
  (a) terminal cost c_T in {0, 1, 100 (paper), 10000} on the shortage at the end of the horizon,
  (b) a hard terminal constraint E(H) >= 0 (and c_T = 0).
Reported per variant: the smallest zero-shortage horizon H_0 (unmet <= 1 dose-day for it and all larger tested H),
J relative to backward-fill and excess, to see whether the terminal treatment moves H_0 below H_min.
"""
import os
import sys
import numpy as np
import casadi as ca

import model as M
import exp_mpc as X
from model import CFG_MAIN as CFG

OUT = os.environ.get("OUT", "out")
TAB = os.path.join(OUT, "tables")
HS = list(range(10, 23))


def solver_hard_terminal(cfg, H, delta):
    ni, npp = cfg.n_i, cfg.n_d
    smin = lambda a, b: -ca.logsumexp(ca.vertcat(-X.KAPPA * a, -X.KAPPA * b)) / X.KAPPA
    sabs = lambda e: ca.sqrt(e * e + delta * delta)
    u = ca.SX.sym("u", H); p = ca.SX.sym("p", ni + npp + 3)
    S = p[0]; I = [p[1 + j] for j in range(ni)]; Pr = p[1 + ni]; pipe = [p[2 + ni + j] for j in range(npp)]; Ph = p[2 + ni + npp]
    Nn = cfg.N / X.SC; J = 0
    for j in range(H):
        E = Ph - cfg.m * Pr
        J += cfg.c_s * 0.5 * (-E + sabs(E)) + cfg.c_h * 0.5 * (E + sabs(E))
        new_inf = cfg.beta * S * sum(I) / Nn; tr = smin(Pr, Ph / cfg.m)
        Pr, Ph = Pr + cfg.rho * I[-1] - tr, Ph + pipe[-1] - cfg.m * tr
        S, I = S - new_inf, [new_inf] + I[:-1]; pipe = [u[j]] + pipe[:-1]
    E_end = Ph - cfg.m * Pr
    J += 1e-9 * ca.sumsqr(u)
    return ca.nlpsol("mpc_hard", "ipopt", {"x": u, "p": p, "f": J, "g": E_end},
                     {"ipopt.print_level": 0, "print_time": 0, "ipopt.tol": 1e-9, "ipopt.max_iter": 500})


def run_hard(cfg, H, cap):
    solver = solver_hard_terminal(cfg, H, X.DELTA)
    x = M.init_state(cfg); guess, pi = np.zeros(H), np.zeros(cfg.T)
    for t in range(cfg.T):
        sol = solver(x0=guess / X.SC, p=X.state_vec(x), lbx=np.zeros(H), ubx=np.full(H, cap / X.SC), lbg=0.0, ubg=np.inf)
        useq = np.array(sol["x"]).flatten() * X.SC
        pi[t] = useq[0]; guess = np.concatenate([useq[1:], useq[-1:]])
        x = M.step(x, pi[t], cfg)
    return pi


def main():
    os.makedirs(TAB, exist_ok=True)
    w = M.window_quantities(CFG, CFG.pi_max)
    res_bf = M.simulate(CFG, w["pi"]); J_bf = M.metrics(CFG, res_bf, w["pi"])["J_raw"]
    variants = [("c_T = 0", dict(c_T=0.0)), ("c_T = 1", dict(c_T=1.0)), ("c_T = 100 (paper)", dict(c_T=100.0)), ("c_T = 10000", dict(c_T=10000.0)), ("hard E(H) >= 0", None)]
    rows, h0 = [], {}
    for name, kw in variants:
        sw = {}
        for H in HS:
            if kw is None:
                pi = run_hard(CFG.with_(c_T=0.0), H, CFG.pi_max); sw[H] = X.evaluate(CFG, pi)
            else:
                c = CFG.with_(**kw); pi = X.run_mpc(c, H, c.pi_max); sw[H] = X.evaluate(c, pi)
            rows.append([name, H, f"{sw[H]['short']/CFG.NM:.5f}", f"{sw[H]['excess']/CFG.NM:.4f}", f"{sw[H]['J']/J_bf:.3f}"])
        h0[name] = X.first_solving(sw, HS)
        print(name, "H0 =", h0[name], flush=True)
    M.write_csv(os.path.join(TAB, "tab_mpc_terminal.csv"), ["terminal treatment", "H", "unmet_over_Nm", "excess_over_Nm", "J_over_J_BF"], rows)
    M.write_csv(os.path.join(TAB, "tab_mpc_terminal_H0.csv"), ["terminal treatment", "H0_zero_shortage_horizon", "H_min_formula"],
                [[n, h0[n], w["H_min"]] for n, _ in variants])
    print("done")


if __name__ == "__main__":
    main()
