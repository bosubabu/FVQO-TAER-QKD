"""
CPTP Kraus noise channels, Beer-Lambert optical fiber attenuation, singular-safe
Uhlmann fidelity, and sequential quantum channel evolution:
  N_ij = A_amp o K_phase o D_depol

Strictly trace-preserving: sum_k E_k^dagger E_k = I.
All matrix square roots in fidelity computation use Hermitian eigendecomposition
(np.linalg.eigh) with non-negative eigenvalue clamping so zero LinAlgWarning is emitted.
"""

import numpy as np
from typing import List, Optional, Union
from qiskit.quantum_info import DensityMatrix
from .circuits import get_bell_density_matrix

# Single-qubit Pauli basis matrices
I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y2 = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def compute_beer_lambert_transmittance(
    distance_km: float,
    alpha_db_per_km: float = 0.08,
    coupling_loss_db: float = 0.25,
) -> float:
    """
    Computes physical optical fiber photon survival probability (transmittance) via the
    Beer-Lambert attenuation law:
      T(d) = 10^(-(alpha * d + coupling_loss) / 10)
    Returns value clipped cleanly in [1e-6, 1.0].
    """
    d = max(0.0, float(distance_km))
    alpha = max(0.0, float(alpha_db_per_km))
    coupling = max(0.0, float(coupling_loss_db))
    attenuation_db = alpha * d + coupling
    transmittance = float(10.0 ** (-attenuation_db / 10.0))
    return float(np.clip(transmittance, 1e-6, 1.0))


def uhlmann_fidelity(
    rho_a: Union[DensityMatrix, np.ndarray],
    rho_b: Union[DensityMatrix, np.ndarray],
) -> float:
    """
    Computes singular-safe Uhlmann fidelity:
      F(rho, sigma) = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2
    Uses np.linalg.eigh on Hermitian-symmetrized density matrices with explicit
    non-negative eigenvalue clamping so singular/rank-deficient matrices never emit LinAlgWarning.
    """
    a = np.asarray(rho_a.data if isinstance(rho_a, DensityMatrix) else rho_a, dtype=complex)
    b = np.asarray(rho_b.data if isinstance(rho_b, DensityMatrix) else rho_b, dtype=complex)

    a = 0.5 * (a + a.conj().T)
    b = 0.5 * (b + b.conj().T)

    evals_a, evecs_a = np.linalg.eigh(a)
    evals_a = np.maximum(np.real(evals_a), 0.0)
    sqrt_a = (evecs_a * np.sqrt(evals_a)) @ evecs_a.conj().T

    inner = sqrt_a @ b @ sqrt_a
    inner = 0.5 * (inner + inner.conj().T)
    evals_inner = np.maximum(np.real(np.linalg.eigvalsh(inner)), 0.0)

    fid = float(np.sum(np.sqrt(evals_inner)) ** 2)
    return float(np.clip(fid, 0.0, 1.0))


def create_depolarizing_kraus(p_d: float) -> List[np.ndarray]:
    """
    Completely Positive Trace-Preserving (CPTP) depolarizing channel:
      D(rho) = (1 - p_d) * rho + (p_d / 2) * I_2
    Satisfies sum_k E_k^dagger E_k = I_2.
    """
    p_d = float(np.clip(p_d, 0.0, 1.0))
    e0 = np.sqrt(max(0.0, 1.0 - 0.75 * p_d)) * I2
    e1 = np.sqrt(0.25 * p_d) * X2
    e2 = np.sqrt(0.25 * p_d) * Y2
    e3 = np.sqrt(0.25 * p_d) * Z2
    return [e0, e1, e2, e3]


def create_phase_damping_kraus(q_d: float) -> List[np.ndarray]:
    """
    CPTP phase damping channel (pure optical phase dephasing).
    Satisfies sum_k P_k^dagger P_k = I_2.
    """
    q_d = float(np.clip(q_d, 0.0, 1.0))
    p0 = np.array([[1.0, 0.0], [0.0, np.sqrt(max(0.0, 1.0 - q_d))]], dtype=complex)
    p1 = np.array([[0.0, 0.0], [0.0, np.sqrt(q_d)]], dtype=complex)
    return [p0, p1]


def create_amplitude_damping_kraus(gamma_amp: float) -> List[np.ndarray]:
    """
    CPTP amplitude damping channel modeling asymmetric state relaxation |1> -> |0>.
    Satisfies sum_k A_k^dagger A_k = I_2.
    """
    gamma_amp = float(np.clip(gamma_amp, 0.0, 1.0))
    a0 = np.array([[1.0, 0.0], [0.0, np.sqrt(max(0.0, 1.0 - gamma_amp))]], dtype=complex)
    a1 = np.array([[0.0, np.sqrt(gamma_amp)], [0.0, 0.0]], dtype=complex)
    return [a0, a1]


def verify_trace_preservation(kraus_ops: List[np.ndarray], tol: float = 1e-7) -> bool:
    """Verifies completeness relation: sum_k E_k^dagger E_k == Identity."""
    dim = kraus_ops[0].shape[0]
    total = sum(op.conj().T @ op for op in kraus_ops)
    identity = np.eye(dim, dtype=complex)
    return bool(np.allclose(total, identity, atol=tol))


def lift_to_two_qubits(kraus_1q: List[np.ndarray], target_qubit: int = 1) -> List[np.ndarray]:
    """Lifts single-qubit Kraus operators to 2-qubit Hilbert space."""
    lifted = []
    for k in kraus_1q:
        if target_qubit == 1:
            lifted.append(np.kron(I2, k))
        else:
            lifted.append(np.kron(k, I2))
    return lifted


def evolve_density_matrix_kraus(rho: DensityMatrix, kraus_ops: List[np.ndarray]) -> DensityMatrix:
    """
    Applies CPTP map rho' = sum_k E_k rho E_k^dagger.
    Guarantees Hermiticity and exact unit trace with zero ComplexWarning.
    """
    data = rho.data
    out = np.zeros_like(data, dtype=complex)
    for op in kraus_ops:
        out += op @ data @ op.conj().T

    out = 0.5 * (out + out.conj().T)
    tr = float(np.real(np.trace(out)))
    if tr > 0.0:
        out = out / tr

    return DensityMatrix(out)


class CPTPChannel:
    """
    Physical quantum optical link channel combining Beer-Lambert photon erasure
    with sequential trace-preserving CPTP noise:
      N_ij = A_amp o K_phase o D_depol
    """

    def __init__(
        self,
        depol_prob: float = 0.01,
        phase_damping: float = 0.01,
        channel_loss: Optional[float] = None,
        amp_damping: Optional[float] = None,
        distance_km: float = 15.0,
        alpha_db_per_km: float = 0.08,
        coupling_loss_db: float = 0.25,
        delay_ms: float = 10.0,
        decoherence: float = 0.03,
    ):
        self.depol_prob = float(np.clip(depol_prob, 0.0, 1.0))
        self.phase_damping = float(np.clip(phase_damping, 0.0, 1.0))
        self.distance_km = float(max(0.0, distance_km))
        self.alpha_db_per_km = float(max(0.0, alpha_db_per_km))
        self.coupling_loss_db = float(max(0.0, coupling_loss_db))

        # Beer-Lambert optical erasure loss fraction (used for heralded photon transmittance)
        if channel_loss is None:
            self.transmittance = compute_beer_lambert_transmittance(
                self.distance_km, self.alpha_db_per_km, self.coupling_loss_db
            )
            self.channel_loss = float(1.0 - self.transmittance)
        else:
            self.channel_loss = float(np.clip(channel_loss, 0.0, 1.0))
            self.transmittance = float(1.0 - self.channel_loss)

        # In-qubit amplitude damping parameter (defaults proportionally if not separated)
        if amp_damping is None:
            self.amp_damping = self.channel_loss
        else:
            self.amp_damping = float(np.clip(amp_damping, 0.0, 1.0))

        self.delay_ms = float(delay_ms)
        self.decoherence = float(decoherence)

    def get_kraus_depol_2q(self, target_qubit: int = 1) -> List[np.ndarray]:
        return lift_to_two_qubits(create_depolarizing_kraus(self.depol_prob), target_qubit)

    def get_kraus_phase_2q(self, target_qubit: int = 1) -> List[np.ndarray]:
        return lift_to_two_qubits(create_phase_damping_kraus(self.phase_damping), target_qubit)

    def get_kraus_loss_2q(self, target_qubit: int = 1) -> List[np.ndarray]:
        return lift_to_two_qubits(create_amplitude_damping_kraus(self.amp_damping), target_qubit)

    def evolve(self, rho: DensityMatrix, target_qubit: int = 1) -> DensityMatrix:
        """Executes sequential CPTP evolution: A_amp o K_phase o D_depol."""
        rho_d = evolve_density_matrix_kraus(rho, self.get_kraus_depol_2q(target_qubit))
        rho_p = evolve_density_matrix_kraus(rho_d, self.get_kraus_phase_2q(target_qubit))
        rho_a = evolve_density_matrix_kraus(rho_p, self.get_kraus_loss_2q(target_qubit))
        return rho_a

    def compute_link_fidelity(self, target_qubit: int = 1) -> float:
        """Evaluates physical Uhlmann entanglement fidelity for a Bell pair across this link."""
        ideal_bell = get_bell_density_matrix()
        noisy_bell = self.evolve(ideal_bell, target_qubit)
        return uhlmann_fidelity(ideal_bell, noisy_bell)


def apply_cptp_channel(
    rho: DensityMatrix,
    depol_prob: float,
    phase_damping: float,
    channel_loss: float,
    amp_damping: Optional[float] = None,
    target_qubit: int = 1,
) -> DensityMatrix:
    """Convenience helper applying sequential CPTP noise to a DensityMatrix."""
    channel = CPTPChannel(
        depol_prob=depol_prob,
        phase_damping=phase_damping,
        channel_loss=channel_loss,
        amp_damping=amp_damping if amp_damping is not None else channel_loss,
    )
    return channel.evolve(rho, target_qubit)


def evaluate_entanglement_fidelity(
    rho: DensityMatrix,
    ideal_rho: Optional[DensityMatrix] = None,
) -> float:
    """Computes singular-safe Uhlmann entanglement fidelity F(rho_ideal, rho)."""
    if ideal_rho is None:
        ideal_rho = get_bell_density_matrix()
    return uhlmann_fidelity(ideal_rho, rho)
