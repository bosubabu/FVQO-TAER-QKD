"""
Baseline 2: Measurement-Device-Independent (MDI)-QKD System.

Implements authentic two-arm relay quantum mechanics:
- Photons from Alice (A -> R) and Bob (B -> R) traverse distinct optical fiber
  paths toward an untrusted intermediate Bell-State Measurement (BSM) relay node R.
- Both arms suffer genuine physical Beer-Lambert fiber loss, CPTP Kraus noise, and
  uncompensated coherent fiber birefringence drift.
- At relay R, applies two-photon Hong-Ou-Mandel (HOM) interference imperfection
  and true 4-qubit linear-optical Bell-State Measurement projection onto resolvable
  Bell states |Psi+> and |Psi-> (naturally yielding ~50% coincidence limit without
  hardcoded penalties), followed by partial trace and Pauli feed-forward correction.
"""

import time
import numpy as np
import networkx as nx
from typing import List, Optional, Tuple
from qiskit.quantum_info import DensityMatrix
from ..network.topology import QuantumNetworkTopology
from ..network.routing import RoutingPath, TopologyAwareEntanglementRouter, compute_path_stability
from ..quantum.channels import create_depolarizing_kraus, evolve_density_matrix_kraus
from ..protocols.key_exchange import MultiHopQKDProtocol, QKDExchangeResult
from ..config.parameters import FVQOTAERConfig

I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

_PSI_PLUS = np.array([0.0, 1.0, 1.0, 0.0], dtype=complex) / np.sqrt(2.0)
_PSI_MINUS = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / np.sqrt(2.0)
_P_PSI_PLUS = np.outer(_PSI_PLUS, _PSI_PLUS.conj())
_P_PSI_MINUS = np.outer(_PSI_MINUS, _PSI_MINUS.conj())


class MDIQKDBaseline:
    """
    Authentic MDI-QKD physical simulator via intermediate untrusted BSM relay.
    """

    def __init__(
        self,
        topology: QuantumNetworkTopology,
        config: Optional[FVQOTAERConfig] = None,
        seed: Optional[int] = None,
    ):
        self.topology = topology
        self.cfg = config or FVQOTAERConfig()
        self.rng = np.random.default_rng(seed)
        self.router_eval = TopologyAwareEntanglementRouter(topology, config=self.cfg.routing)

    def select_relay_paths(self, source: int, target: int) -> Tuple[int, List[int], List[int]]:
        """
        Selects an intermediate untrusted relay node R != source, target
        minimizing total path hop distance (A->R + B->R).
        """
        candidates = [n for n in self.topology.graph.nodes() if n not in (source, target)]
        if not candidates:
            return source, [source, target], [target]

        try:
            sp = nx.shortest_path(self.topology.graph, source=source, target=target)
            if len(sp) >= 3:
                mid_idx = len(sp) // 2
                relay = sp[mid_idx]
                return relay, sp[: mid_idx + 1], list(reversed(sp[mid_idx:]))
        except nx.NetworkXNoPath:
            pass

        best_relay = candidates[0]
        best_cost = float("inf")
        best_a: List[int] = [source, candidates[0]]
        best_b: List[int] = [target, candidates[0]]

        for r in candidates:
            try:
                p_a = nx.shortest_path(self.topology.graph, source=source, target=r)
                p_b = nx.shortest_path(self.topology.graph, source=target, target=r)
                total_len = len(p_a) + len(p_b) - 2
                if total_len < best_cost:
                    best_cost = total_len
                    best_relay = r
                    best_a = p_a
                    best_b = p_b
            except nx.NetworkXNoPath:
                continue

        return best_relay, best_a, best_b

    def _linear_optical_bsm_swap(
        self, rho_Aa: DensityMatrix, rho_Bb: DensityMatrix
    ) -> Tuple[DensityMatrix, float]:
        """
        Executes physical 4-qubit linear-optical entanglement swapping at untrusted relay:
        1. Applies Hong-Ou-Mandel interference visibility depolarizing error p = 1 - V_HOM
           onto interfering photon arm 'a'.
        2. Forms joint state [A, B, a, b] cleanly via Kronecker product & index permutation.
        3. Projects relay modes (a, b) onto resolvable Bell states |Psi+> and |Psi->,
           takes exact partial trace over (a, b), applies classical Pauli feed-forward
           corrections (X for |Psi+>, XZ for |Psi->) on Bob's qubit, and returns the
           conditioned mixture rho_AB along with exact BSM success probability p_bsm.
        """
        hom_err = float(np.clip(1.0 - self.topology.noise_cfg.hom_visibility, 0.0, 1.0))
        if hom_err > 0.0:
            hom_kraus = [np.kron(I2, op) for op in create_depolarizing_kraus(hom_err)]
            rho_Aa = evolve_density_matrix_kraus(rho_Aa, hom_kraus)

        # Joint 4-qubit matrix ordered [A, a, B, b] -> permute to [A, B, a, b]
        rho_4_aa_bb = np.kron(rho_Aa.data, rho_Bb.data)
        t8 = rho_4_aa_bb.reshape(2, 2, 2, 2, 2, 2, 2, 2)
        t_ab_ab = np.transpose(t8, (0, 2, 1, 3, 4, 6, 5, 7)).reshape(16, 16)

        branches = [
            (_P_PSI_PLUS, X2),
            (_P_PSI_MINUS, X2 @ Z2),
        ]

        acc_rho = np.zeros((4, 4), dtype=complex)
        total_prob = 0.0

        for proj_ab, corr_b in branches:
            op_4q = np.kron(np.eye(4, dtype=complex), proj_ab)
            post = op_4q @ t_ab_ab @ op_4q.conj().T
            prob = float(np.real(np.trace(post)))
            if prob > 1e-12:
                # Partial trace over (a, b): shape (dim_AB=4, dim_ab=4, dim_AB'=4, dim_ab'=4)
                rho_ab_unnorm = np.trace(post.reshape(4, 4, 4, 4), axis1=1, axis2=3)
                corr_2q = np.kron(I2, corr_b)
                rho_corrected = corr_2q @ rho_ab_unnorm @ corr_2q.conj().T
                acc_rho += rho_corrected
                total_prob += prob

        if total_prob > 1e-12:
            acc_rho /= total_prob
        else:
            acc_rho = np.eye(4, dtype=complex) / 4.0
            total_prob = 0.0

        acc_rho = 0.5 * (acc_rho + acc_rho.conj().T)
        tr = float(np.real(np.trace(acc_rho)))
        if tr > 0.0:
            acc_rho /= tr

        return DensityMatrix(acc_rho), float(np.clip(total_prob, 0.0, 1.0))

    def execute_session(
        self,
        source: int,
        target: int,
        shots: Optional[int] = None,
    ) -> QKDExchangeResult:
        """
        Executes MDI-QKD session routing both source and target arms to intermediate
        relay R, executing true 4-qubit linear-optical BSM projection & dual-basis POVM.
        """
        t0 = time.perf_counter()
        raw_pulses = int(shots) if shots is not None else self.cfg.federated.raw_pulses_per_round

        relay, nodes_a, nodes_b = self.select_relay_paths(source, target)
        path_a = self.router_eval.evaluate_path(nodes_a)
        path_b = self.router_eval.evaluate_path(nodes_b)

        protocol = MultiHopQKDProtocol(
            topology=self.topology,
            config=self.cfg,
            seed=int(self.rng.integers(1, 1000000)),
        )

        # Dual-arm physical optical propagation without VQC compensation or stabilization
        rho_Aa, t_a, _, _ = protocol.propagate_state_over_path(
            path=path_a, vqc=None, enable_stabilization=False
        )
        rho_Bb, t_b, _, _ = protocol.propagate_state_over_path(
            path=path_b, vqc=None, enable_stabilization=False
        )

        rho_AB, p_bsm = self._linear_optical_bsm_swap(rho_Aa, rho_Bb)

        # Combined two-arm transmittance modulated by linear-optical BSM resolution efficiency
        combined_transmittance = float(t_a * t_b * p_bsm)
        combined_loss = float(1.0 - np.clip(t_a * t_b, 0.0, 1.0))
        total_hops = path_a.hop_count + path_b.hop_count

        combined_nodes = nodes_a + list(reversed(nodes_b[:-1]))
        combined_edges = path_a.edges + [(v, u) for (u, v) in reversed(path_b.edges)]

        combined_path = RoutingPath(
            nodes=combined_nodes,
            edges=combined_edges,
            hop_count=total_hops,
            cumulative_fidelity=float(path_a.cumulative_fidelity * path_b.cumulative_fidelity),
            cumulative_loss=combined_loss,
            total_transmittance=combined_transmittance,
            total_delay_ms=float(max(path_a.total_delay_ms, path_b.total_delay_ms) + 3.5),
            total_decoherence=float(path_a.total_decoherence + path_b.total_decoherence),
            stability_score=compute_path_stability(
                [path_a.cumulative_fidelity, path_b.cumulative_fidelity],
                [path_a.cumulative_loss, path_b.cumulative_loss],
                [path_a.total_decoherence, path_b.total_decoherence],
            ),
            is_admissible=bool(path_a.is_admissible and path_b.is_admissible),
        )

        # Classical laser phase-lock / HOM timing sync (1024 B) + relay path setup + BSM heralding
        relay_ctrl_bytes = float(1024.0 + total_hops * 128.0 + (raw_pulses * t_a * t_b) * 0.5)

        return protocol.finalize_metrics_from_state(
            rho=rho_AB,
            path=combined_path,
            path_transmittance=combined_transmittance,
            was_stabilized=False,
            raw_pulses=raw_pulses,
            extra_control_bytes=relay_ctrl_bytes,
            timing_start=t0,
        )
