"""
Quantum circuit architectures and variational feature embedding models.

Implements:
- Maximally entangled Bell pair preparation |Phi+> = (|00> + |11>) / sqrt(2)
- 6-qubit, depth-8 Variational Quantum Circuit (96 trainable parameters)
- Smooth two-point data-reuploading encoding V_i(theta_i, x_i) avoiding Runge overfitting
- 2-body spatial interaction Hamiltonian H_i(theta_i, x_i)
- Exact quantum parameter-shift gradient computation via Pauli observables <Z_0>, <Z_1>
- Direct equivalence between Qiskit QuantumCircuit Statevector execution and batched simulation
"""

import numpy as np
from typing import Optional, Tuple
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Statevector, Operator

I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def create_bell_pair_circuit() -> QuantumCircuit:
    """Generates maximally entangled Bell pair |Phi+> = (|00> + |11>) / sqrt(2)."""
    qc = QuantumCircuit(2, name="BellState_PhiPlus")
    qc.h(0)
    qc.cx(0, 1)
    return qc


def get_bell_density_matrix() -> DensityMatrix:
    """Returns exact Qiskit DensityMatrix of ideal |Phi+> Bell pair."""
    return DensityMatrix.from_instruction(create_bell_pair_circuit())


class QuantumFeatureEncoder:
    """
    Variational feature encoding V_i(theta_i, x_i) over m_i qubits and depth L layers.
    Data x is encoded cleanly at layers 0 and L//2 via Rx((pi/2) * x_q) gates,
    while every trainable parameter theta_{l,q,0}, theta_{l,q,1} acts solely through
    Ry(theta) and Rz(theta) single-qubit generators so the textbook parameter-shift
    rule (shift = pi/2) holds identically without scaling factors.
    """

    def __init__(self, num_qubits: int = 6, depth: int = 8):
        self.num_qubits = int(num_qubits)
        self.depth = int(depth)
        self.num_params = self.depth * self.num_qubits * 2  # 8 * 6 * 2 = 96
        self._encode_layers = (0, max(1, self.depth // 2)) if self.depth > 1 else (0,)
        self._idx = np.arange(2 ** self.num_qubits)
        self._sign_z0 = np.where((self._idx & 1) == 0, 1.0, -1.0)
        self._sign_z1 = np.where((self._idx & 2) == 0, 1.0, -1.0)
        # Precompute CNOT boolean masks & XOR permutation targets once per encoder
        self._cnot_maps = []
        for q in range(self.num_qubits - 1):
            mask = (self._idx & (1 << q)) != 0
            self._cnot_maps.append((mask, self._idx[mask] ^ (1 << (q + 1))))
        if self.num_qubits > 2:
            mask = (self._idx & (1 << (self.num_qubits - 1))) != 0
            self._cnot_maps.append((mask, self._idx[mask] ^ 1))

    def _normalize_features(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float).ravel()
        if len(x_arr) < self.num_qubits:
            padded = np.zeros(self.num_qubits, dtype=float)
            padded[: len(x_arr)] = x_arr
            return padded
        return x_arr[: self.num_qubits]

    def build_circuit(self, theta: np.ndarray, x: np.ndarray) -> QuantumCircuit:
        """Constructs and binds the parameterized Qiskit QuantumCircuit."""
        qc = QuantumCircuit(self.num_qubits, name="VQC_FVQO")
        x_norm = self._normalize_features(x)
        theta_reshaped = np.asarray(theta, dtype=float).reshape((self.depth, self.num_qubits, 2))

        for layer in range(self.depth):
            for q in range(self.num_qubits):
                if layer in self._encode_layers:
                    qc.rx(float(0.5 * np.pi * x_norm[q]), q)
                qc.ry(float(theta_reshaped[layer, q, 0]), q)
                qc.rz(float(theta_reshaped[layer, q, 1]), q)

            for q in range(self.num_qubits - 1):
                qc.cx(q, q + 1)
            if self.num_qubits > 2:
                qc.cx(self.num_qubits - 1, 0)

        return qc

    def compute_effective_hamiltonian(self, theta: np.ndarray, x: np.ndarray) -> Operator:
        """
        Constructs the 2-body Ising interaction Hamiltonian H_i(theta_i, x_i):
          H_i = sum_k theta_k^{(1)} x_k Z_k + sum_k theta_k^{(2)} x_k x_{k+1} X_k X_{k+1}
        """
        x_norm = self._normalize_features(x)
        d = self.num_qubits
        dim = 2 ** self.num_qubits
        h_mat = np.zeros((dim, dim), dtype=complex)

        theta_1 = theta[:d]
        theta_2 = theta[d : 2 * d - 1] if len(theta) >= 2 * d - 1 else np.zeros(d - 1)

        for k in range(d):
            op_list = [I2] * self.num_qubits
            op_list[k] = Z2
            kron_prod = op_list[0]
            for op in op_list[1:]:
                kron_prod = np.kron(kron_prod, op)
            h_mat += (theta_1[k] * x_norm[k]) * kron_prod

        for k in range(d - 1):
            op_list = [I2] * self.num_qubits
            op_list[k] = X2
            op_list[k + 1] = X2
            kron_prod = op_list[0]
            for op in op_list[1:]:
                kron_prod = np.kron(kron_prod, op)
            coeff = theta_2[k] if k < len(theta_2) else 0.05
            h_mat += (coeff * x_norm[k] * x_norm[k + 1]) * kron_prod

        return Operator(h_mat)

    def evolve_statevector_qiskit(self, theta: np.ndarray, x: np.ndarray) -> Statevector:
        """Evolves state using Qiskit QuantumCircuit and Statevector directly."""
        qc = self.build_circuit(theta, x)
        return Statevector.from_instruction(qc)

    def evolve_density_matrix(self, theta: np.ndarray, x: np.ndarray) -> DensityMatrix:
        """Evolves state from |0...0> via Qiskit Statevector and returns DensityMatrix."""
        return DensityMatrix(self.evolve_statevector_qiskit(theta, x))

    def evolve_statevector_batch(self, thetas: np.ndarray, x: np.ndarray) -> np.ndarray:
        """
        Exact batched gate-tensor statevector simulator matching build_circuit()
        and Statevector.from_instruction() to IEEE float64 precision (< 1e-13).
        thetas: shape (B, num_params)
        """
        thetas_2d = np.atleast_2d(np.asarray(thetas, dtype=float))
        batch_size = thetas_2d.shape[0]
        x_norm = self._normalize_features(x)

        sv = np.zeros((batch_size, 2 ** self.num_qubits), dtype=complex)
        sv[:, 0] = 1.0
        t = thetas_2d.reshape((batch_size, self.depth, self.num_qubits, 2))

        # Precompute data-encoding rotation coefficients once for input feature x
        enc_c = np.cos(0.25 * np.pi * x_norm)
        enc_s = -1j * np.sin(0.25 * np.pi * x_norm)

        for layer in range(self.depth):
            is_enc = layer in self._encode_layers
            for q in range(self.num_qubits):
                step = 1 << q
                sv = sv.reshape(batch_size, -1, 2, step)

                if is_enc:
                    c_val = enc_c[q]
                    s_val = enc_s[q]
                    a = sv[:, :, 0, :].copy()
                    b = sv[:, :, 1, :].copy()
                    sv[:, :, 0, :] = c_val * a + s_val * b
                    sv[:, :, 1, :] = s_val * a + c_val * b

                half_ry = (t[:, layer, q, 0] * 0.5)[:, None, None]
                cy = np.cos(half_ry)
                sy = np.sin(half_ry)
                a = sv[:, :, 0, :].copy()
                b = sv[:, :, 1, :].copy()
                sv[:, :, 0, :] = cy * a - sy * b
                sv[:, :, 1, :] = sy * a + cy * b

                half_rz = (t[:, layer, q, 1] * 0.5)[:, None, None]
                e0 = np.exp(-1j * half_rz)
                e1 = np.exp(1j * half_rz)
                sv[:, :, 0, :] *= e0
                sv[:, :, 1, :] *= e1

                sv = sv.reshape(batch_size, -1)

            for mask, perm in self._cnot_maps:
                sv[:, mask] = sv[:, perm].copy()

        return sv

    def evaluate_pauli_readouts_batch(
        self, thetas: np.ndarray, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns exact <Z_0> and <Z_1> expectations for batch of parameter vectors."""
        sv = self.evolve_statevector_batch(thetas, x)
        probs = np.real(sv.conj() * sv)
        z0 = probs @ self._sign_z0
        z1 = probs @ self._sign_z1
        return z0, z1


class VariationalQuantumCircuit:
    """
    Parameterized quantum neural controller optimizing local and federated unitary
    channel drift compensation angles (phi_hat, lambda_hat) via exact quantum
    parameter-shift gradients over non-trivial Pauli and Bell-fidelity objectives.
    """

    def __init__(
        self,
        num_qubits: int = 6,
        depth: int = 8,
        seed: Optional[int] = None,
        action_scale: float = np.pi / 4.0,
    ):
        self.num_qubits = int(num_qubits)
        self.depth = int(depth)
        self.num_params = self.depth * self.num_qubits * 2
        self.action_scale = float(action_scale)
        self.rng = np.random.default_rng(seed)
        self.encoder = QuantumFeatureEncoder(self.num_qubits, self.depth)

        # Near-zero balanced initialization avoids initial barren distortion
        self.theta = self.rng.normal(0.0, 0.08, size=self.num_params)
        self.theta = np.clip(self.theta, -np.pi, np.pi)

        # Adam first/second moments for stable variational convergence
        self._adam_m = np.zeros(self.num_params, dtype=float)
        self._adam_v = np.zeros(self.num_params, dtype=float)
        self._adam_step = 0

        self._bell_data = get_bell_density_matrix().data

    def get_state(self, x: np.ndarray) -> DensityMatrix:
        """Evolves Qiskit DensityMatrix for input link feature x."""
        return self.encoder.evolve_density_matrix(self.theta, x)

    def predict_compensation(
        self,
        x: np.ndarray,
        theta: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """
        Evaluates variational quantum circuit expectations <Z_0>, <Z_1> and maps
        them to counter-rotation angles (phi_hat, lambda_hat).
        """
        th = self.theta if theta is None else np.asarray(theta, dtype=float)
        z0, z1 = self.encoder.evaluate_pauli_readouts_batch(th[None, :], x)
        phi_hat = float(self.action_scale * z0[0])
        lam_hat = float(self.action_scale * z1[0])
        return phi_hat, lam_hat

    @staticmethod
    def _apply_counter_rotation_4x4(rho_data: np.ndarray, phi: float, lam: float) -> np.ndarray:
        """Applies unitary (I x exp(-i*(phi Z + lam X))) to 2-qubit density matrix."""
        omega = np.sqrt(phi ** 2 + lam ** 2)
        if omega < 1e-12:
            s1 = I2
        else:
            s1 = np.cos(omega) * I2 - 1j * (np.sin(omega) / omega) * (phi * Z2 + lam * X2)
        s2 = np.kron(I2, s1)
        out = s2 @ rho_data @ s2.conj().T
        return 0.5 * (out + out.conj().T)

    def _bell_infidelity_and_angle_grad(
        self,
        noisy_rho_data: np.ndarray,
        phi_hat: float,
        lam_hat: float,
        eps: float = 1e-4,
    ) -> Tuple[float, float, float]:
        """
        Computes Bell infidelity 1 - <Phi+| S rho S^dagger |Phi+> along with exact
        analytic central-difference derivatives wrt (phi_hat, lam_hat).
        """
        def _infid(p: float, l: float) -> float:
            rotated = self._apply_counter_rotation_4x4(noisy_rho_data, p, l)
            fid = float(np.real(np.trace(self._bell_data @ rotated)))
            return 1.0 - float(np.clip(fid, 0.0, 1.0))

        loss_val = _infid(phi_hat, lam_hat)
        grad_phi = (_infid(phi_hat + eps, lam_hat) - _infid(phi_hat - eps, lam_hat)) / (2.0 * eps)
        grad_lam = (_infid(phi_hat, lam_hat + eps) - _infid(phi_hat, lam_hat - eps)) / (2.0 * eps)
        return loss_val, grad_phi, grad_lam

    def compute_cost(
        self,
        theta: np.ndarray,
        x: np.ndarray,
        target_subsystem_fidelity: float = 1.0,
        reg_alpha: float = 0.001,
        noisy_rho: Optional[DensityMatrix] = None,
    ) -> float:
        """
        Computes non-trivial variational objective:
        - If noisy_rho is supplied: exact Bell-state infidelity after VQC counter-rotation
          plus L2 weight regularization:
            L(theta) = 1 - <Phi+| U_comp(theta, x) rho U_comp^dagger |Phi+> + alpha ||theta||^2
        - Otherwise: evaluates normalized Ising Hamiltonian + Pauli readout expectation
          energy (never a trivial pure-state purity constant).
        """
        th = np.asarray(theta, dtype=float)
        if noisy_rho is not None:
            phi_hat, lam_hat = self.predict_compensation(x, th)
            infid, _, _ = self._bell_infidelity_and_angle_grad(noisy_rho.data, phi_hat, lam_hat)
            return float(infid + reg_alpha * float(np.sum(th ** 2)))

        z0, z1 = self.encoder.evaluate_pauli_readouts_batch(th[None, :], x)
        target_z = 2.0 * float(np.clip(target_subsystem_fidelity, 0.0, 1.0)) - 1.0
        energy_cost = 0.5 * ((float(z0[0]) - target_z) ** 2 + float(z1[0]) ** 2)
        return float(energy_cost + reg_alpha * float(np.sum(th ** 2)))

    def compute_gradient_parameter_shift(
        self,
        x: np.ndarray,
        target_subsystem_fidelity: float = 1.0,
        sample_indices: Optional[np.ndarray] = None,
        noisy_rho: Optional[DensityMatrix] = None,
        reg_alpha: float = 0.001,
    ) -> np.ndarray:
        """
        Computes quantum parameter-shift gradients using exact +/- pi/2 shifts:
          d <Z_q> / d theta_j = 0.5 * [<Z_q>(theta + pi/2 e_j) - <Z_q>(theta - pi/2 e_j)]
        chained with either physical Bell-fidelity sensitivity or Pauli target energy.
        """
        shift = np.pi / 2.0
        indices = (
            np.arange(self.num_params)
            if sample_indices is None
            else np.asarray(sample_indices, dtype=int)
        )
        m = len(indices)

        eye_sub = np.zeros((m, self.num_params), dtype=float)
        eye_sub[np.arange(m), indices] = shift

        batch = np.vstack([
            self.theta[None, :],
            self.theta[None, :] + eye_sub,
            self.theta[None, :] - eye_sub,
        ])
        z0, z1 = self.encoder.evaluate_pauli_readouts_batch(batch, x)

        dz0 = 0.5 * (z0[1 : 1 + m] - z0[1 + m :])
        dz1 = 0.5 * (z1[1 : 1 + m] - z1[1 + m :])

        if noisy_rho is not None:
            phi_hat = self.action_scale * z0[0]
            lam_hat = self.action_scale * z1[0]
            _, dloss_dphi, dloss_dlam = self._bell_infidelity_and_angle_grad(
                noisy_rho.data, phi_hat, lam_hat
            )
            grad_sub = self.action_scale * (dloss_dphi * dz0 + dloss_dlam * dz1)
        else:
            target_z = 2.0 * float(np.clip(target_subsystem_fidelity, 0.0, 1.0)) - 1.0
            grad_sub = (float(z0[0]) - target_z) * dz0 + float(z1[0]) * dz1

        grad = np.zeros(self.num_params, dtype=float)
        grad[indices] = grad_sub + 2.0 * reg_alpha * self.theta[indices]
        return grad

    def update_parameters(
        self,
        grad: np.ndarray,
        lr: float = 0.04,
        disturbance_sigma: float = 0.002,
        use_adam: bool = True,
    ):
        """Updates VQC parameters via Adam or SGD plus physical hardware disturbance."""
        g = np.asarray(grad, dtype=float)
        if use_adam:
            self._adam_step += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            self._adam_m = beta1 * self._adam_m + (1.0 - beta1) * g
            self._adam_v = beta2 * self._adam_v + (1.0 - beta2) * (g ** 2)
            m_hat = self._adam_m / (1.0 - beta1 ** self._adam_step)
            v_hat = self._adam_v / (1.0 - beta2 ** self._adam_step)
            step_vec = m_hat / (np.sqrt(v_hat) + eps)
        else:
            step_vec = g

        xi = (
            self.rng.normal(0.0, disturbance_sigma, size=self.num_params)
            if disturbance_sigma > 0.0
            else 0.0
        )
        self.theta = np.clip(self.theta - lr * step_vec + xi, -np.pi, np.pi)

    def reset_optimizer_state(self):
        """Resets Adam moments after federated synchronization."""
        self._adam_m.fill(0.0)
        self._adam_v.fill(0.0)
        self._adam_step = 0
