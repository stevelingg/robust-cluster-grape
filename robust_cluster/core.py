"""Static objects: Pauli algebra, the target gate, the cluster state and the
figures of merit.  No file I/O here.

Conventions (match the RIQC paper):
  * qubit 1 is the leftmost tensor factor
  * initial state |1>^N, the ground state of sum_j Z_j  (Z|1> = -|1>)
  * target = ground state of H_C = Z1 X2 + sum_j X_{j-1} Z_j X_{j+1} + X_{N-1} Z_N,
    i.e. every stabiliser K_j has eigenvalue -1
  * gate C^(X) = 1 - 2 P_{--},  P_{--} = (1 - X1 - X2 + X1X2)/4
"""
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


# --------------------------------------------------------------------------- operators
def op_on(n: int, ops: dict) -> np.ndarray:
    """Tensor product on n qubits, ops = {site (0-based): 2x2 matrix}, identity elsewhere.

    TODO: implement with functools.reduce(np.kron, ...).
    """
    raise NotImplementedError


# --------------------------------------------------------------------------- the gate
def projector_mm() -> np.ndarray:
    """P_{--} = (1 - X1 - X2 + X1X2)/4 on two qubits.  TODO"""
    raise NotImplementedError


def target_gate() -> np.ndarray:
    """C^(X) = 1 - 2 P_{--}  (4x4, Hermitian and unitary).  TODO"""
    raise NotImplementedError


def analytic_hamiltonian(g: float, dg: float = 0.0) -> np.ndarray:
    """H0 + dg X1X2 = (g + dg) X1X2 - g X1 - g X2  (coupling-only error).  TODO"""
    raise NotImplementedError


def gate_time(g: float) -> float:
    """T_g = pi / (4 g).  TODO"""
    raise NotImplementedError


def analytic_infidelity(dg_over_g):
    """Closed form J0 = sin^2(pi/4 * dg/g).  Vectorised over dg_over_g.  TODO"""
    raise NotImplementedError


def analytic_ensemble_infidelity(Delta: float) -> float:
    """Mean of J0 over dg/g ~ U(-Delta, Delta).

    Derive it yourself and check it in tests/ (expect ~5.1e-4 at Delta = 0.05).  TODO
    """
    raise NotImplementedError


# --------------------------------------------------------------------------- figures of merit
def gate_infidelity(U: np.ndarray, V: np.ndarray) -> float:
    """J_gate = 1 - |Tr(V^dag U)|^2 / d^2  (global-phase insensitive).  TODO"""
    raise NotImplementedError


def state_infidelity(psi: np.ndarray, phi: np.ndarray) -> float:
    """1 - |<phi|psi>|^2.  TODO"""
    raise NotImplementedError


# --------------------------------------------------------------------------- cluster state
def cluster_stabilisers(n: int) -> list:
    """[K_1, ..., K_n] as dense 2^n x 2^n matrices (paper's Eq. 9 terms).  TODO"""
    raise NotImplementedError


def cluster_hamiltonian(n: int) -> np.ndarray:
    """H_C = sum_j K_j.  TODO"""
    raise NotImplementedError


def initial_state(n: int) -> np.ndarray:
    """|1>^n as a vector of length 2^n.  TODO"""
    raise NotImplementedError


# --------------------------------------------------------------------------- chain simulator
def apply_two_qubit(psi: np.ndarray, U: np.ndarray, j: int, n: int) -> np.ndarray:
    """Apply a 4x4 U on sites (j, j+1) of an n-qubit state without building 2^n x 2^n matrices.

    Hint: reshape psi to (2**j, 4, 2**(n-j-2)) and contract the middle index.  TODO
    """
    raise NotImplementedError


def apply_chain(psi: np.ndarray, gates: list, order=None) -> np.ndarray:
    """Apply gates[j] on bond (j, j+1).  Default order: bond 0, 1, ..., n-2
    (i.e. U_{N-1,N} ... U_{1,2} |psi>).  Order matters once gates are imperfect.  TODO"""
    raise NotImplementedError


def cluster_state(n: int) -> np.ndarray:
    """Ideal target |psi_C> = prod C^(X) |1>^n.  TODO"""
    raise NotImplementedError


def invariant_infidelity(gates: list, n: int) -> float:
    """Paper's J = 1 - Tr(I I_T)/Tr(I_T^2), I = U (sum_j Z_j) U^dag, I_T = H_C.

    Needed for a like-for-like comparison with the paper's figures.
    Full 2^n x 2^n unitary, so keep n <= ~10.  TODO
    """
    raise NotImplementedError
