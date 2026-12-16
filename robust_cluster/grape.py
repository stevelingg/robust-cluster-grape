"""Ensemble GRAPE for one two-qubit gate.  No file I/O here.

Model (one bond, M piecewise-constant bins, dt = T/M):
    H_k^(s) = (g + dg^(s)) X1X2 + sum_j ( w_{j,k} X_j + f_{j,k} Z_j )
Controls u in R^{4 x M}, rows ordered [w1, w2, f1, f2].
Cost:
    Jbar(u) = 1 - 1/(16 S) sum_s |Tr(C^(X)^dag U^(s)(u))|^2
"""
from dataclasses import dataclass

import numpy as np

CONTROL_NAMES = ("X1", "X2", "Z1", "Z2")


@dataclass
class GateProblem:
    """Everything that defines one optimisation problem (filled from the config)."""
    g: float
    T: float
    M: int
    controls: tuple = CONTROL_NAMES
    u_max: float | None = None

    @property
    def dt(self) -> float:
        return self.T / self.M


def sample_errors(rng: np.random.Generator, S: int, delta: float, g: float) -> np.ndarray:
    """S static coupling errors dg^(s) ~ U(-delta g, delta g).  TODO"""
    raise NotImplementedError


def slice_hamiltonians(problem: GateProblem, u: np.ndarray, dg: float) -> list:
    """[H_1, ..., H_M] for one ensemble member.  TODO"""
    raise NotImplementedError


def propagate(problem: GateProblem, u: np.ndarray, dg: float) -> np.ndarray:
    """U(T) = exp(-i H_M dt) ... exp(-i H_1 dt)  (note the time ordering).  TODO"""
    raise NotImplementedError


def ensemble_cost(problem: GateProblem, u: np.ndarray, dgs: np.ndarray) -> float:
    """Jbar(u) averaged over the sampled dgs.  TODO"""
    raise NotImplementedError


def ensemble_cost_and_grad(problem: GateProblem, u: np.ndarray, dgs: np.ndarray):
    """(Jbar, dJbar/du) with the gradient shaped like u.

    Decide: first-order GRAPE (dU_k ~ -i dt H_c U_k) or exact Frechet derivative.
    Whatever you choose, tests/test_grape.py checks it against finite differences.  TODO
    """
    raise NotImplementedError


def initial_controls(problem: GateProblem, rng: np.random.Generator, kind: str, noise: float) -> np.ndarray:
    """Starting point.  kind = "analytic_plus_noise": w = -g * (T_g/T), f = 0, plus noise;
    kind = "random": noise only.  TODO"""
    raise NotImplementedError


def optimise(problem: GateProblem, u0: np.ndarray, rng: np.random.Generator,
             S: int, delta: float, redraw_every: int, maxiter: int, method: str = "L-BFGS-B",
             callback=None) -> dict:
    """Minimise Jbar, redrawing the ensemble every `redraw_every` iterations (as in the paper).

    Return a dict of arrays ready to save, e.g.
        {"u_opt": ..., "cost_history": ..., "n_iter": ..., "converged": ...}
    TODO
    """
    raise NotImplementedError
