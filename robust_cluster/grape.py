"""
Ensemble GRAPE for one two-qubit gate.  No file I/O here.

Model (one bond, M piecewise-constant bins, dt = T/M):
    H_k^(s) = (g + dg^(s)) X1X2 + sum_j ( w_{j,k} X_j + f_{j,k} Z_j )
Controls u in R^{4 x M}, rows ordered [w1, w2, f1, f2].

Cost:
    Jbar(u) = 1 - 1/(16 S) sum_s |Tr(C^(X)^dag U^(s)(u))|^2
"""
from dataclasses import dataclass

import numpy as np

from robust_cluster.core import X1, X2, X1X2, Z, op_on, gate_infidelity, target_gate, gate_time

from scipy.linalg import expm, expm_frechet

CONTROL_NAMES = ("X1", "X2", "Z1", "Z2")

Z1 = op_on(2, {0: Z})
Z2 = op_on(2, {1: Z})

@dataclass
class GateProblem:
    """
    Everything that defines one optimisation problem (filled from the config).
    """
    g: float
    T: float
    M: int
    controls: tuple = CONTROL_NAMES
    u_max: float | None = None

    @property
    def dt(self) -> float:
        return self.T / self.M


def sample_errors(rng: np.random.Generator, S: int, delta: float, g: float) -> np.ndarray:
    """
    Static coupling errors dg^(s) ~ U(-delta g, delta g) for the s'th ensemble.
    """
    return rng.uniform(-g*delta, g*delta, S)


def slice_hamiltonians(problem: GateProblem, u: np.ndarray, dg: float) -> list:
    """
    [H_1, ..., H_M] for one ensemble member.
    """
    g = problem.g
    M = problem.M
    
    Hamiltonians = []
    
    for i in range(M):
        u_column = u[:, i]
        Hamiltonians.append((g+dg)*X1X2 + u_column[0]*X1 + u_column[1]*X2
                            + u_column[2]*Z1 + u_column[3]*Z2)
        
    return Hamiltonians


def propagate(problem: GateProblem, u: np.ndarray, dg: float) -> np.ndarray:
    """
    U(T) = exp(-i H_M dt) ... exp(-i H_1 dt)  (note the time ordering).
    """
    dt = problem.dt
    
    unitary = np.eye(4, dtype=complex)
    
    Hamiltonians = slice_hamiltonians(problem, u, dg)
    
    for i in range(len(Hamiltonians)):
        unitary = expm(-1j * Hamiltonians[i] * dt) @ unitary
        
    return unitary


def ensemble_cost(problem: GateProblem, u: np.ndarray, dgs: np.ndarray) -> float:
    """
    Jbar(u) averaged over the sampled dgs.
    """
    J_u = []
    target = target_gate()
    
    for dg in dgs:
        unitary = propagate(problem, u, dg)
        J_u.append(gate_infidelity(unitary, target))
    
    return np.mean(J_u)


def ensemble_cost_and_grad(problem: GateProblem, u: np.ndarray, dgs: np.ndarray):
    """
    (Jbar, dJbar/du) with the gradient shaped like u.

    Uses exact Fréchet GRAPE. See README for the exact equation.
    """
    M = problem.M
    dt = problem.dt
    S = len(dgs)
    control_operators = (X1, X2, Z1, Z2)
    
    target = target_gate()
    
    J_total = 0.0
    J_grad_total = np.zeros_like(u, dtype=float)
    
    for dg in dgs:
        identity = np.eye(4, dtype=complex)
        
        propagators = []
        forward = [identity]
        backward = [identity] * (M+1)
        
        Hamiltonians = slice_hamiltonians(problem, u, dg)
        
        for i in range(M):
            propagators.append(expm(-1j * Hamiltonians[i] * dt))
            
        for i, propagator in enumerate(propagators):
            forward.append(propagator @ forward[i])
            
            backward[M-1-i] = backward[M-i] @ propagators[-(i+1)]
            
        z = np.vdot(target, forward[-1])
        
        J_total += 1 - np.abs(z)**2 / 16
        
        for k in range(M):
            H_k = Hamiltonians[k]
            Q_k = -1j * H_k * dt
            
            for alpha in range(len(control_operators)):
                E_alpha = -1j * control_operators[alpha] * dt
                dU_du_k = expm_frechet(Q_k, E_alpha, compute_expm=False)
                dU_du = backward[k+1] @ dU_du_k @ forward[k]
                
                J_grad_total[alpha][k] += -0.125 * np.real(np.conjugate(z) * np.vdot(target, dU_du))
                
    return J_total / S, J_grad_total / S
        

def initial_controls(problem: GateProblem, rng: np.random.Generator, kind: str, noise: float) -> np.ndarray:
    """
    Starting point.
    kind = "analytic_plus_noise": w = -g * (T_g/T), f = 0, plus noise;
    kind = "random": noise only.
    """
    g = problem.g
    
    u = np.zeros(((len(problem.controls)), problem.M))
    
    noise_matrix = rng.normal(loc=0.0, scale=noise, size=((len(problem.controls)), problem.M))
    
    u += noise_matrix
    
    amplitude = -problem.g * gate_time(problem.g) / problem.T
    
    if kind == "analytic_plus_noise":
        u[0, :] += amplitude
        u[1, :] += amplitude
    
    elif kind != "random":
        raise ValueError("kind must be analytic_plus_noise or random (case-sensitive).")
        
    return u


def optimise(problem: GateProblem, u0: np.ndarray, rng: np.random.Generator,
             S: int, delta: float, redraw_every: int, maxiter: int, method: str = "L-BFGS-B",
             callback=None) -> dict:
    """
    Minimise Jbar, redrawing the ensemble every `redraw_every` iterations (as in the paper).

    Return a dict of arrays ready to save, e.g.
        {"u_opt": ..., "cost_history": ..., "n_iter": ..., "converged": ...}
    """
    raise NotImplementedError
