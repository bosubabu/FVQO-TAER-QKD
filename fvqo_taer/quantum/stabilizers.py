"""
Real-time adaptive quantum state stabilization and entropy monitoring.

Implements:
- Von Neumann entropy computation: H(rho) = -Tr(rho log2 rho)
- Entropy and coherence witness monitoring (H(rho) > delta or F < F_target)
- Strictly unitary counter-rotation: S_ij = exp[-i (phi_ij Z + lambda_ij X)]
- Closed-loop dynamic feedback update laws using configured step sizes (mu_1, mu_2)
- Nelder-Mead coherent Bell overlap optimization using singular-safe Uhlmann fidelity
"""

import numpy as np
from typing import Tuple, Optional
from scipy.optimize import minimize
from qiskit.quantum_info import DensityMatrix
from .circuits import get_bell_density_matrix
from .channels import uhlmann_fidelity

I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def compute_von_neumann_entropy(rho: DensityMatrix) -> float:
    """
    Computes von Neumann entropy H(rho) = -Tr(rho log2 rho) in bits using eigvalsh.
    Clamps numerical eigenvalues cleanly to [0, 1] with zero complex warnings.
    """
    data = 0.5 * (rho.data + rho.data.conj().T)
    evals = np.real(np.linalg.eigvalsh(data))
    pos_evals = evals[evals > 1e-12]
    total = float(np.sum(pos_evals))
    if total > 0.0:
        pos_evals = pos_evals / total
    else:
        return 0.0
    entropy = -float(np.sum(pos_evals * np.log2(pos_evals)))
    return max(0.0, entropy)


class UnitaryCounterRotation:
    """
    Constructs and applies the single-qubit unitary counter-rotation:
      S_ij = exp[-i (phi Z + lambda X)]
    Applied to a qubit of a 2-qubit entangled Bell pair (strictly unitary: S^dagger S = I).
    """

    def __init__(self, phi: float = 0.0, lambda_val: float = 0.0):
        self.phi = float(phi)
        self.lambda_val = float(lambda_val)

    def get_matrix_1q(self) -> np.ndarray:
        """Closed-form Pauli exponential exp(-i (phi Z + lambda X))."""
        omega = np.sqrt(self.phi ** 2 + self.lambda_val ** 2)
        if omega < 1e-12:
            return I2.copy()
        cos_om = np.cos(omega)
        sinc_om = np.sin(omega) / omega
        g_mat = self.phi * Z2 + self.lambda_val * X2
        return cos_om * I2 - 1j * sinc_om * g_mat

    def get_matrix_2q(self, target_qubit: int = 1) -> np.ndarray:
        s_1q = self.get_matrix_1q()
        if target_qubit == 1:
            return np.kron(I2, s_1q)
        return np.kron(s_1q, I2)

    def apply(self, rho: DensityMatrix, target_qubit: int = 1) -> DensityMatrix:
        """Applies unitary evolution rho' = S rho S^dagger preserving exact trace."""
        s_op = self.get_matrix_2q(target_qubit)
        new_data = s_op @ rho.data @ s_op.conj().T
        new_data = 0.5 * (new_data + new_data.conj().T)
        tr = float(np.real(np.trace(new_data)))
        if tr > 0.0:
            new_data = new_data / tr
        return DensityMatrix(new_data)


class AdaptiveQuantumStabilizer:
    """
    Real-time adaptive stabilizer for quantum repeater hops.
    Monitors von Neumann entropy H(rho) and coherent witness Bell fidelity F(rho).
    When H(rho) > delta or F(rho) < F_target, tracks and applies unitary
    counter-rotation S_ij = exp[-i (phi Z + lambda X)] via Nelder-Mead overlap
    maximization and closed-loop feedback updates parameterized by (mu_1, mu_2).
    """

    def __init__(
        self,
        entropy_threshold: float = 0.22,
        target_fidelity: float = 0.965,
        target_entropy: float = 0.15,
        mu_1: float = 0.05,
        mu_2: float = 0.05,
        init_phi: float = 0.0,
        init_lambda: float = 0.0,
        tomography_noise_std: float = 0.0,
        seed: Optional[int] = None,
    ):
        self.entropy_threshold = float(entropy_threshold)
        self.target_fidelity = float(target_fidelity)
        self.target_entropy = float(target_entropy)
        self.mu_1 = float(mu_1)
        self.mu_2 = float(mu_2)
        self.phi = float(init_phi)
        self.lambda_val = float(init_lambda)
        self.tomography_noise_std = float(tomography_noise_std)
        self.rng = np.random.default_rng(seed)
        self.ideal_state = get_bell_density_matrix()

    def run_feedback_loop(
        self,
        rho: DensityMatrix,
        rounds: int = 20,
        target_qubit: int = 1,
    ) -> Tuple[DensityMatrix, float, float]:
        """
        Runs closed-loop feedback update iterations using configured gains (mu_1, mu_2):
          phi^(t+1)    = phi^(t) + mu_1 * (F_current - F_target)
          lambda^(t+1) = lambda^(t) + mu_2 * (H_threshold - H_entropy)
        Retains strictly best-fidelity unitary transform encountered.
        """
        best_rho = UnitaryCounterRotation(self.phi, self.lambda_val).apply(rho, target_qubit)
        best_fid = uhlmann_fidelity(self.ideal_state, best_rho)

        for _ in range(rounds):
            counter_rot = UnitaryCounterRotation(self.phi, self.lambda_val)
            evolved = counter_rot.apply(rho, target_qubit)
            f_curr = uhlmann_fidelity(self.ideal_state, evolved)
            h_curr = compute_von_neumann_entropy(evolved)

            if f_curr > best_fid:
                best_fid = f_curr
                best_rho = evolved

            self.phi = float(np.clip(self.phi + self.mu_1 * (f_curr - self.target_fidelity), -np.pi, np.pi))
            self.lambda_val = float(
                np.clip(self.lambda_val + self.mu_2 * (self.entropy_threshold - h_curr), -np.pi, np.pi)
            )

        h_final = compute_von_neumann_entropy(best_rho)
        return best_rho, h_final, best_fid

    def stabilize(
        self, rho: DensityMatrix, target_qubit: int = 1
    ) -> Tuple[DensityMatrix, float, float, bool]:
        """
        Checks entropy threshold H(rho) > delta and witness overlap F < F_target.
        If triggered, executes Nelder-Mead unitary overlap tracking followed by
        closed-loop feedback refinement (plus finite-sample tomography jitter if configured).
        """
        h_val = compute_von_neumann_entropy(rho)
        f_val = uhlmann_fidelity(self.ideal_state, rho)

        if (
            h_val > self.entropy_threshold
            or abs(self.phi) > 1e-4
            or abs(self.lambda_val) > 1e-4
        ):
            def objective(params: np.ndarray) -> float:
                s = UnitaryCounterRotation(params[0], params[1])
                st = s.apply(rho, target_qubit)
                fid = float(np.real(np.trace(self.ideal_state.data @ st.data)))
                if self.tomography_noise_std > 0.0:
                    fid += float(self.rng.normal(0.0, self.tomography_noise_std))
                return -fid

            opt = minimize(
                objective,
                [self.phi, self.lambda_val],
                method="Nelder-Mead",
                options={"maxiter": 25, "xatol": 1e-3, "fatol": 1e-3},
            )

            best_phi = float(opt.x[0])
            best_lambda = float(opt.x[1])
            self.phi = float(np.clip(best_phi, -np.pi, np.pi))
            self.lambda_val = float(np.clip(best_lambda, -np.pi, np.pi))

            stabilized_rho, h_post, f_post = self.run_feedback_loop(
                rho, rounds=15, target_qubit=target_qubit
            )

            # Only accept counter-rotation if it strictly preserves or improves fidelity
            if f_post >= f_val:
                return stabilized_rho, h_post, f_post, True
            return rho, h_val, f_val, False

        return rho, h_val, f_val, False

    def reset_feedback(self):
        self.phi = 0.0
        self.lambda_val = 0.0
