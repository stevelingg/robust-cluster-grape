"""
Static objects: Pauli algebra, the target gate, the cluster state and the
figures of merit.  No file I/O here.

Conventions (match the RIQC paper):
  * qubit 1 is the leftmost tensor factor
  * initial state |1>^N, the ground state of sum_j Z_j  (Z|1> = -|1>)
  * target = ground state of H_C = Z1 X2 + sum_j X_{j-1} Z_j X_{j+1} + X_{N-1} Z_N,
    i.e. every stabiliser K_j has eigenvalue -1
  * gate C^(X) = 1 - 2 P_{--},  P_{--} = (1 - X1 - X2 + X1X2)/4
"""
import numpy as np
from functools import reduce

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def op_on(n: int, ops: dict) -> np.ndarray:
    """
    Tensor product on n qubits, ops = {site (0-based): 2x2 matrix}, identity elsewhere.
    """
    mats = [ops.get(i, I2) for i in range(n)]
    return reduce(np.kron, mats)


I4 = op_on(2, {})
X1 = op_on(2, {0: X})
X2 = op_on(2, {1: X})
X1X2 = op_on(2, {0: X, 1:X})


def projector_mm() -> np.ndarray:
    """
    P_{--} = (1 - X1 - X2 + X1X2)/4 on two qubits.
    """
    return (I4 - X1 - X2 + X1X2)/4


def target_gate() -> np.ndarray:
    """
    C^(X) = 1 - 2 P_{--}  (4x4, Hermitian and unitary).
    """
    return I4 - 2*projector_mm()


def analytic_hamiltonian(g: float, dg: float = 0.0) -> np.ndarray:
    """
    H0 + dg X1X2 = (g + dg) X1X2 - g X1 - g X2  (coupling-only error).
    """
    return (g+dg)*X1X2 - g*X1 - g*X2


def gate_time(g: float) -> float:
    """
    T_g = pi / (4 g).
    """
    return np.pi/(4*g)


def analytic_infidelity(dg_over_g):
    """
    Closed form J0 = sin^2(pi/4 * dg/g).  Vectorised over dg_over_g.
    """
    return np.sin((np.pi/4) * (dg_over_g))**2


def analytic_ensemble_infidelity(delta: float) -> float:
    """
    Mean of J0 over dg/g ~ U(-delta, delta).
    """
    if delta == 0:
        return 0.0
    
    return 0.5 - np.sin(np.pi*delta/2)/(np.pi*delta)


def gate_infidelity(U: np.ndarray, V: np.ndarray) -> float:
    """
    J_gate = 1 - |Tr(V^dag U)|^2 / 16.
    """
    return 1 - np.abs(np.vdot(V, U))**2/16 # np.vdot == Tr(V^dag U)


def state_infidelity(psi: np.ndarray, phi: np.ndarray) -> float:
    """
    1 - |<phi|psi>|^2.
    """
    return 1 - np.abs(np.vdot(phi, psi))**2


def cluster_stabilisers(n: int) -> list:
    """
    [K_1, ..., K_n] as dense 2^n x 2^n matrices.
    
    K_1 = Z_1 X_2
    K_j = X_j-1 Z_j X_j+1
    K_n = X_n-1 Zn
    """
    Ks = []
    for i in range(n):
        if i == 0:
            Ks.append(op_on(n, {0:Z, 1:X}))
        elif i == n-1:
            Ks.append(op_on(n, {n-2:X, n-1:Z}))
        else:
            Ks.append(op_on(n, {i-1:X, i:Z, i+1:X}))
            
    return Ks


def cluster_hamiltonian(n: int) -> np.ndarray:
    """
    H_C = sum_j K_j.
    """
    return sum(cluster_stabilisers(n))


def initial_state(n: int) -> np.ndarray:
    """
    |1>^n as a vector of length 2^n.
    """
    product_state = np.zeros(2**n, dtype=complex)
    product_state[-1] = 1
    return product_state


def apply_two_qubit(psi: np.ndarray, U: np.ndarray, j: int, n: int) -> np.ndarray:
    """
    Apply a 4x4 U on sites (j, j+1) of an n-qubit state without building 2^n x 2^n matrices.

    Reshape psi to (2**j, 4, 2**(n-j-2)) and contract the middle index.
    
    Note: 0-based index
    """
    psi = np.reshape(psi, (2**j, 4, 2**(n-j-2)))
    psi_new = np.einsum("bd, adc->abc", U, psi)
    psi_new = np.reshape(psi_new, 2**n)
    return psi_new


def apply_chain(psi: np.ndarray, gates: list, order=None) -> np.ndarray:
    """
    Apply gates[j] on bond (j, j+1).  Default order: bond 0, 1, ..., n-2
    (i.e. U_{N-1,N} ... U_{1,2} |psi>).  Order matters once gates are imperfect.
    """
    n = len(gates) + 1

    if order is None:
        order = range(n-1)
    
    for i in order:
        psi = apply_two_qubit(psi, gates[i], i, n)

    return psi


def cluster_state(n: int) -> np.ndarray:
    """
    Ideal target |psi_C> = prod C^(X) |1>^n.
    """
    psi = initial_state(n)
    gates = [target_gate()] * (n-1)
    return apply_chain(psi, gates)

