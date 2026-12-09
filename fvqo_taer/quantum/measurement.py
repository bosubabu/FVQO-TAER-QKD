"""
Dual-basis POVM projective sampling, direct parity mismatch counting, and
genuine Shor-Preskill asymptotic secret key distillation.

Implements:
- Projective measurement in computational (Z) and Hadamard (X) bases
- Basis sifting between Alice and Bob
- Direct bitstring parity mismatch counting ('01', '10') via Qiskit sample_memory
- Exact QBER evaluation: QBER = N_err / N_sifted
- Genuine Shor-Preskill privacy amplification & key rate:
    r = max(0.0, 1.0 - f_EC * h_2(e_Z) - h_2(e_X))
    K_secure = floor(N_sifted * r)
"""

import numpy as np
from typing import Dict, Tuple, Optional, Any
from qiskit.quantum_info import DensityMatrix

H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
H_2Q = np.kron(H2, H2)


def binary_entropy(p: float) -> float:
    """Computes binary Shannon entropy h_2(p) in bits."""
    p = float(np.clip(p, 0.0, 1.0))
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


class DualBasisPOVMSampler:
    """
    Executes physical dual-basis POVM projective measurement sampling on 2-qubit
    entangled quantum states using Qiskit DensityMatrix.sample_memory.
    """

    def __init__(self, shots: int = 2000, p_z_basis: float = 0.82, seed: Optional[int] = None):
        self.shots = int(max(0, shots))
        self.p_z = float(np.clip(p_z_basis, 0.05, 0.95))
        self.rng = np.random.default_rng(seed)

    def sample(self, rho: DensityMatrix) -> Dict[str, Any]:
        """
        Executes projective POVM measurement sampling across Z and X bases:
        1. Alice and Bob independently pick Z (prob p_z) or X (prob 1 - p_z).
        2. Basis sifting retains shots with matching measurement bases.
        3. Computational basis (Z) and rotated Hadamard basis (X) outcomes are
           sampled via Qiskit DensityMatrix.sample_memory.
        4. Bit errors ('01' and '10' parity mismatches) are directly counted.
        """
        if self.shots <= 0:
            return {
                "total_shots": 0,
                "sifted_shots": 0,
                "z_shots": 0,
                "x_shots": 0,
                "z_errors": 0,
                "x_errors": 0,
                "qber": 0.5,
                "qber_z": 0.5,
                "qber_x": 0.5,
            }

        alice_bases = self.rng.choice(["Z", "X"], size=self.shots, p=[self.p_z, 1.0 - self.p_z])
        bob_bases = self.rng.choice(["Z", "X"], size=self.shots, p=[self.p_z, 1.0 - self.p_z])

        sifted_mask = alice_bases == bob_bases
        n_sifted = int(np.sum(sifted_mask))
        if n_sifted == 0:
            return {
                "total_shots": self.shots,
                "sifted_shots": 0,
                "z_shots": 0,
                "x_shots": 0,
                "z_errors": 0,
                "x_errors": 0,
                "qber": 0.5,
                "qber_z": 0.5,
                "qber_x": 0.5,
            }

        sifted_bases = alice_bases[sifted_mask]
        n_z = int(np.sum(sifted_bases == "Z"))
        n_x = int(np.sum(sifted_bases == "X"))

        # Hermitize and unit-normalize Z and X density matrices cleanly
        rho_z_data = 0.5 * (rho.data + rho.data.conj().T)
        tr_z = float(np.real(np.trace(rho_z_data)))
        if tr_z > 0.0:
            rho_z_data = rho_z_data / tr_z
        rho_z = DensityMatrix(rho_z_data)

        rho_x_data = H_2Q @ rho_z_data @ H_2Q.conj().T
        rho_x_data = 0.5 * (rho_x_data + rho_x_data.conj().T)
        tr_x = float(np.real(np.trace(rho_x_data)))
        if tr_x > 0.0:
            rho_x_data = rho_x_data / tr_x
        rho_x = DensityMatrix(rho_x_data)

        samples_z = rho_z.sample_memory(shots=n_z) if n_z > 0 else np.array([])
        samples_x = rho_x.sample_memory(shots=n_x) if n_x > 0 else np.array([])

        z_errors = int(np.sum((samples_z == "01") | (samples_z == "10"))) if len(samples_z) > 0 else 0
        x_errors = int(np.sum((samples_x == "01") | (samples_x == "10"))) if len(samples_x) > 0 else 0

        total_errors = z_errors + x_errors
        qber = float(total_errors / n_sifted) if n_sifted > 0 else 0.5
        qber_z = float(z_errors / n_z) if n_z > 0 else qber
        qber_x = float(x_errors / n_x) if n_x > 0 else qber

        return {
            "total_shots": self.shots,
            "sifted_shots": n_sifted,
            "z_shots": n_z,
            "x_shots": n_x,
            "z_errors": z_errors,
            "x_errors": x_errors,
            "qber": qber,
            "qber_z": qber_z,
            "qber_x": qber_x,
        }


def distill_secure_key_shor_preskill(
    n_sifted: int,
    qber_z: float,
    qber_x: float,
    f_ec: float = 1.18,
) -> Tuple[int, float]:
    """
    Genuine Shor-Preskill asymptotic secret key distillation:
      r = max(0.0, 1.0 - f_EC * h_2(e_Z) - h_2(e_X))
      K_secure = floor(N_sifted * r)
    Returns (secure_bits, secret_key_fraction).
    """
    if n_sifted <= 0:
        return 0, 0.0

    e_z = float(np.clip(qber_z, 0.0, 0.5))
    e_x = float(np.clip(qber_x, 0.0, 0.5))
    leakage = f_ec * binary_entropy(e_z) + binary_entropy(e_x)
    r = float(max(0.0, 1.0 - leakage))

    secure_bits = int(np.floor(n_sifted * r))
    return secure_bits, r


def evaluate_qber_and_key(
    rho: DensityMatrix,
    shots: int = 2000,
    p_z: float = 0.82,
    f_ec: float = 1.18,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Convenience interface executing projective sampling and Shor-Preskill distillation."""
    sampler = DualBasisPOVMSampler(shots=shots, p_z_basis=p_z, seed=seed)
    meas_results = sampler.sample(rho)

    k_sec, rate = distill_secure_key_shor_preskill(
        n_sifted=meas_results["sifted_shots"],
        qber_z=meas_results["qber_z"],
        qber_x=meas_results["qber_x"],
        f_ec=f_ec,
    )

    meas_results["secure_key_bits"] = k_sec
    meas_results["secret_key_fraction"] = rate
    meas_results["ec_syndrome_bits"] = float(
        f_ec * binary_entropy(meas_results["qber_z"]) * meas_results["sifted_shots"]
    )
    return meas_results
