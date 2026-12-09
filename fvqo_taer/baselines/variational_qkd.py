"""
Baseline 3: Localized Variational Quantum Circuit (VQC)-based QKD Model.

Implements authentic non-federated local VQC optimization:
- Optimizes local 6-qubit, depth-8 VQC strictly on the source node's local incident
  edges via exact quantum parameter-shift gradients (no federated parameter averaging)
- Routes via static unweighted shortest-hop path (no topology-aware S(P) selection)
- Passes the genuinely trained local VQC directly into MultiHopQKDProtocol
- Does not employ per-hop adaptive entropy-controlled stabilization
"""

import time
import numpy as np
import networkx as nx
from typing import List, Optional, Tuple
from qiskit.quantum_info import DensityMatrix
from ..network.topology import QuantumNetworkTopology, QuantumEdge
from ..network.routing import TopologyAwareEntanglementRouter
from ..quantum.circuits import VariationalQuantumCircuit, get_bell_density_matrix
from ..quantum.channels import CPTPChannel
from ..quantum.stabilizers import UnitaryCounterRotation
from ..protocols.key_exchange import MultiHopQKDProtocol, QKDExchangeResult
from ..config.parameters import FVQOTAERConfig


class VariationalQKDBaseline:
    """
    Localized VQC-QKD baseline: learns purely on local source edges without
    federated aggregation across nodes and uses greedy shortest-hop routing.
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

        self.local_vqc = VariationalQuantumCircuit(
            num_qubits=self.topology.net_cfg.qubits_per_node,
            depth=self.topology.net_cfg.circuit_depth,
            seed=int(self.rng.integers(1, 1000000)),
        )
        self.router_eval = TopologyAwareEntanglementRouter(topology, config=self.cfg.routing)
        self._ideal_bell = get_bell_density_matrix()
        self._local_edge_cache: dict = {}

    def _get_local_noisy_samples(self, node_id: int) -> List[Tuple[QuantumEdge, DensityMatrix]]:
        """Pre-evolves source node's incident links under real CPTP + drift physics."""
        if node_id in self._local_edge_cache:
            return self._local_edge_cache[node_id]

        nc = self.topology.noise_cfg
        samples = []
        for edge in self.topology.get_incident_edges(node_id):
            cptp = CPTPChannel(
                depol_prob=edge.depol_prob,
                phase_damping=edge.phase_damping,
                channel_loss=edge.channel_loss,
                amp_damping=edge.amp_damping,
                distance_km=edge.distance_km,
                alpha_db_per_km=nc.fiber_attenuation_db_per_km,
                coupling_loss_db=nc.coupling_loss_db,
                delay_ms=edge.delay_ms,
                decoherence=edge.decoherence,
            )
            rho = cptp.evolve(self._ideal_bell, target_qubit=1)
            drift = UnitaryCounterRotation(phi=edge.drift_phi, lambda_val=edge.drift_lambda)
            rho_drifted = drift.apply(rho, target_qubit=1)
            samples.append((edge, rho_drifted))

        self._local_edge_cache[node_id] = samples
        return samples

    def find_greedy_path(self, source: int, target: int) -> List[int]:
        """Static unweighted shortest-hop routing ignoring fidelity and loss constraints."""
        try:
            return nx.shortest_path(self.topology.graph, source=source, target=target)
        except nx.NetworkXNoPath:
            return [source, target]

    def optimize_local_vqc(self, source: int, steps: int = 12):
        """Trains local VQC strictly on incident edges of source node via parameter-shift."""
        samples = self._get_local_noisy_samples(source)
        if not samples:
            return

        n_coords = self.cfg.federated.param_sample_coords
        for _ in range(steps):
            edge, rho_noisy = samples[int(self.rng.integers(0, len(samples)))]
            sample_idx = (
                self.rng.choice(self.local_vqc.num_params, size=n_coords, replace=False)
                if 0 < n_coords < self.local_vqc.num_params
                else None
            )
            grad = self.local_vqc.compute_gradient_parameter_shift(
                x=edge.feature_vector,
                sample_indices=sample_idx,
                noisy_rho=rho_noisy,
                reg_alpha=self.cfg.federated.regularization_alpha,
            )
            self.local_vqc.update_parameters(
                grad=grad,
                lr=self.cfg.federated.learning_rate,
                disturbance_sigma=self.cfg.federated.perturbation_sigma,
                use_adam=True,
            )

    def execute_session(
        self,
        source: int,
        target: int,
        shots: Optional[int] = None,
        local_steps: int = 12,
    ) -> QKDExchangeResult:
        """
        Trains local VQC (if local_steps > 0), selects static shortest-hop path,
        and executes physical multi-hop propagation using trained local_vqc.
        """
        t0 = time.perf_counter()
        if local_steps > 0:
            self.optimize_local_vqc(source=source, steps=local_steps)

        path_nodes = self.find_greedy_path(source, target)
        routing_path = self.router_eval.evaluate_path(path_nodes)

        # Flooding route discovery without global topology table + local telemetry overhead
        num_nodes = len(self.topology.nodes_data)
        flood_ctrl_bytes = float(num_nodes * 64.0)
        local_elapsed_ms = (time.perf_counter() - t0) * 1000.0

        protocol = MultiHopQKDProtocol(
            topology=self.topology,
            config=self.cfg,
            seed=int(self.rng.integers(1, 1000000)),
        )
        return protocol.execute_transmission(
            path=routing_path,
            vqc=self.local_vqc,
            enable_stabilization=False,
            shots=shots,
            extra_control_bytes=flood_ctrl_bytes,
            extra_latency_ms=local_elapsed_ms,
        )
