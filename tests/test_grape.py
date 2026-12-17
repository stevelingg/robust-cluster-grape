"""
Checks for grape.py: the gradient must match finite differences, and the
analytic pulse must reproduce the benchmark.
"""
import numpy as np

from robust_cluster import core
from robust_cluster.grape import GateProblem, ensemble_cost, ensemble_cost_and_grad, propagate


def test_analytic_pulse_reproduces_benchmark():
    g = 1.0
    prob = GateProblem(g=g, T=core.gate_time(g), M=5)
    u = np.zeros((4, prob.M))
    u[0:2] = -g                      # w1 = w2 = -g, f = 0
    for d in (-0.05, 0.05):
        U = propagate(prob, u, d * g)
        assert np.isclose(core.gate_infidelity(U, core.target_gate()), core.analytic_infidelity(d), atol=1e-12)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    prob = GateProblem(g=1.0, T=3 * core.gate_time(1.0), M=8)
    u = rng.normal(size=(4, prob.M))
    dgs = np.array([-0.05, 0.01, 0.04])
    _, grad = ensemble_cost_and_grad(prob, u, dgs)
    eps = 1e-6
    num = np.zeros_like(u)
    for idx in np.ndindex(u.shape):
        e = np.zeros_like(u); e[idx] = eps
        num[idx] = (ensemble_cost(prob, u + e, dgs) - ensemble_cost(prob, u - e, dgs)) / (2 * eps)
    # exact gradient: expect ~1e-9; first-order GRAPE gradient will be looser
    assert np.max(np.abs(grad - num)) < 1e-6
