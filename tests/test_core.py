"""Analytic checks for core.py.  These fail with NotImplementedError until you
implement the stubs; they are the spec.  Tolerances are deliberately tight."""
import numpy as np
import pytest
from scipy.linalg import expm

from robust_cluster import core


def test_target_gate_is_hermitian_and_unitary():
    C = core.target_gate()
    assert np.allclose(C, C.conj().T)
    assert np.allclose(C @ C, np.eye(4))


def test_analytic_hamiltonian_generates_target_up_to_phase():
    g = 1.3
    U = expm(-1j * core.analytic_hamiltonian(g) * core.gate_time(g))
    assert core.gate_infidelity(U, core.target_gate()) < 1e-12


@pytest.mark.parametrize("d", [-0.05, -0.01, 0.02, 0.05])
def test_benchmark_matches_closed_form(d):
    g = 1.0
    U = expm(-1j * core.analytic_hamiltonian(g, d * g) * core.gate_time(g))
    assert np.isclose(core.gate_infidelity(U, core.target_gate()), core.analytic_infidelity(d), atol=1e-14)


def test_ensemble_benchmark_closed_form_vs_monte_carlo():
    rng = np.random.default_rng(0)
    d = rng.uniform(-0.05, 0.05, 200_000)
    assert np.isclose(core.analytic_ensemble_infidelity(0.05), core.analytic_infidelity(d).mean(), rtol=1e-2)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_ideal_chain_gives_ground_state_of_HC(n):
    psi = core.cluster_state(n)
    for K in core.cluster_stabilisers(n):
        assert np.isclose(np.vdot(psi, K @ psi).real, -1.0)
    assert np.isclose(np.vdot(psi, core.cluster_hamiltonian(n) @ psi).real, -n)


def test_state_infidelity():
    zero = np.array([1, 0], dtype=complex)
    one = np.array([0, 1], dtype=complex)

    assert np.isclose(core.state_infidelity(zero, zero), 0)
    assert np.isclose(core.state_infidelity(zero, one), 1)
    assert np.isclose(core.state_infidelity(zero, 1j * zero), 0)
    

def test_apply_two_qubit_matches_dense_kron():
    n, j = 4, 1
    rng = np.random.default_rng(1)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    U = core.target_gate()
    dense = np.kron(np.kron(np.eye(2**j), U), np.eye(2**(n - j - 2)))
    assert np.allclose(core.apply_two_qubit(psi, U, j, n), dense @ psi)
