"""
libfit.py -- a library of staged-epidemic trajectories on a (beta, seed) grid, used by the model-based controllers.

All trajectories are normalised (fractions of N).  For each (beta, seed):
    I_{j,t}: infectious stages (seed = I_{1,0}),  F_t = new infections in step t (= I_{1,t+1}),  F_{-1} = seed,
    O_t = I_{n_i,t}  (patients diagnosed on day t in the baseline, fixed delay n_i).
A controller 'fits' by choosing grid points that minimise a penalised least-squares loss; no numerical optimiser is needed,
so a fit costs a few milliseconds.
"""
import numpy as np


class Library:
    def __init__(self, n_i=3, T=250, betas=None, log_seeds=None):
        self.n_i, self.T = n_i, T
        self.betas = np.arange(0.25, 1.0501, 0.01) if betas is None else np.asarray(betas, float)
        self.log_seeds = np.linspace(np.log(1e-8), np.log(2e-2), 45) if log_seeds is None else np.asarray(log_seeds, float)
        nb, ns = len(self.betas), len(self.log_seeds)
        B = self.betas[:, None] * np.ones((1, ns))
        seed = np.exp(self.log_seeds)[None, :] * np.ones((nb, 1))
        S = 1.0 - seed
        I = np.zeros((nb, ns, n_i)); I[:, :, 0] = seed
        self.O = np.zeros((nb, ns, T + 1)); self.F = np.zeros((nb, ns, T + 1))     # F[..., t] = new infections in step t
        self.O[:, :, 0] = I[:, :, -1]
        for t in range(T):
            new = np.minimum(B * S * I.sum(axis=2), S)
            S = S - new
            I = np.concatenate([new[:, :, None], I[:, :, :-1]], axis=2)
            self.F[:, :, t] = new
            self.O[:, :, t + 1] = I[:, :, -1]
        self.seed = np.exp(self.log_seeds)

    def idx(self, beta, log_seed):
        return int(np.argmin(np.abs(self.betas - beta))), int(np.argmin(np.abs(self.log_seeds - log_seed)))

    def Fget(self, b, s, j):
        """F_j with F_{-1} = seed and F_j = 0 for j < -1."""
        if j < -1:
            return 0.0
        if j == -1:
            return float(self.seed[s])
        return float(self.F[b, s, j]) if j <= self.T else 0.0

    def presenters(self, w):
        """Presenting patients P_u = sum_d w_d F_{u-d} for all grid points, u = 0..T (fractions of N)."""
        P = np.zeros_like(self.O)
        for d, wt in w.items():
            for u in range(self.T + 1):
                j = u - d
                if j == -1:
                    P[:, :, u] += wt * self.seed[None, :]
                elif j >= 0:
                    P[:, :, u] += wt * self.F[:, :, j]
        return P
