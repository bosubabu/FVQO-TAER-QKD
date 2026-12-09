"""
NetworkX-based dynamic quantum network topology G(V, E) across 10-50 nodes.

Implements:
- 2D Random Geometric Graph with guaranteed spanning connectivity
- Optical Beer-Lambert fiber attenuation transmittance T(d) = 10^(-(alpha*d + coupling)/10)
- Distance-coupled trace-preserving CPTP channel parameters and physical propagation delay
- Systematic + stochastic coherent fiber birefringence drift (delta_phi, delta_lambda)
- Multi-criterion edge weighting using RoutingConfig weights (beta1..beta4)
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from ..config.parameters import NetworkConfig, NoiseConfig, RoutingConfig
from ..quantum.channels import CPTPChannel, compute_beer_lambert_transmittance


@dataclass
class QuantumEdge:
    u: int
    v: int
    distance_km: float
    depol_prob: float
    phase_damping: float
    amp_damping: float
    channel_loss: float
    transmittance: float
    delay_ms: float
    decoherence: float
    drift_phi: float
    drift_lambda: float
    fidelity: float
    weight_vector: np.ndarray    # [f_ij, l_ij, d_ij, c_ij]
    feature_vector: np.ndarray   # Normalized 6-dim telemetry input for VQC

    def update_vectors(self):
        self.weight_vector = np.array(
            [self.fidelity, self.channel_loss, self.delay_ms, self.decoherence],
            dtype=float,
        )
        self.feature_vector = np.array(
            [
                float(np.clip(self.distance_km / 60.0, 0.0, 1.5)),
                float(np.clip(self.depol_prob / 0.03, 0.0, 1.5)),
                float(np.clip(self.phase_damping / 0.03, 0.0, 1.5)),
                float(np.clip(self.channel_loss, 0.0, 1.0)),
                float(np.clip(self.delay_ms / 30.0, 0.0, 1.5)),
                float(np.clip(self.decoherence / 0.15, 0.0, 1.5)),
            ],
            dtype=float,
        )


@dataclass
class QuantumNode:
    node_id: int
    pos: Tuple[float, float]
    num_qubits: int = 6
    channel_quality_vector: Optional[np.ndarray] = None


class QuantumNetworkTopology:
    """
    Dynamic quantum network graph G = (V, E) supporting 10 to 50 nodes.
    Every edge encapsulates genuine physical Beer-Lambert fiber loss, CPTP noise,
    propagation latency, and coherent birefringence drift shared identically across
    all evaluated routing and QKD protocols.
    """

    def __init__(
        self,
        net_cfg: Optional[NetworkConfig] = None,
        noise_cfg: Optional[NoiseConfig] = None,
        routing_cfg: Optional[RoutingConfig] = None,
        seed: Optional[int] = None,
    ):
        self.net_cfg = net_cfg or NetworkConfig()
        self.noise_cfg = noise_cfg or NoiseConfig()
        self.routing_cfg = routing_cfg or RoutingConfig()
        self.rng = np.random.default_rng(seed)
        self.graph = nx.Graph()
        self.nodes_data: Dict[int, QuantumNode] = {}
        self.edges_data: Dict[Tuple[int, int], QuantumEdge] = {}

        self._build_topology()

    def _compute_edge_drift(self, feat: np.ndarray) -> Tuple[float, float]:
        """
        Models physical coherent fiber birefringence/phase drift from normalized
        link properties plus local stochastic environmental perturbation.
        """
        scale = self.noise_cfg.birefringence_drift_scale
        jitter = self.noise_cfg.drift_jitter_std
        sys_phi = scale * (0.55 * feat[0] + 0.30 * feat[4] + 0.15 * feat[5])
        sys_lam = scale * (0.45 * feat[2] + 0.35 * feat[3] + 0.20 * feat[0])
        eps_phi = float(self.rng.normal(0.0, jitter))
        eps_lam = float(self.rng.normal(0.0, jitter))
        return float(sys_phi + eps_phi), float(sys_lam + eps_lam)

    def _compute_edge_cost(
        self, fidelity: float, loss: float, delay_ms: float, decoherence: float
    ) -> float:
        """Uses configured RoutingConfig weights (beta1..beta4) for graph search."""
        r = self.routing_cfg
        return float(
            max(
                1e-4,
                -r.beta1 * np.log(max(1e-4, fidelity))
                + r.beta2 * loss
                + r.beta3 * delay_ms
                + r.beta4 * decoherence,
            )
        )

    def _build_topology(self):
        """Constructs connected random geometric graph and initializes physical channels."""
        n = self.net_cfg.num_nodes
        w, h = self.net_cfg.area_dimension
        radius = self.net_cfg.transmission_radius

        positions = self.rng.uniform(0.0, [w, h], size=(n, 2))

        for i in range(n):
            node = QuantumNode(
                node_id=i,
                pos=(float(positions[i, 0]), float(positions[i, 1])),
                num_qubits=self.net_cfg.qubits_per_node,
            )
            self.nodes_data[i] = node
            self.graph.add_node(i, pos=node.pos)

        for i in range(n):
            for j in range(i + 1, n):
                dist = float(np.linalg.norm(positions[i] - positions[j]))
                if dist <= radius:
                    self._add_quantum_edge(i, j, dist)

        if not nx.is_connected(self.graph):
            complete_g = nx.Graph()
            for i in range(n):
                for j in range(i + 1, n):
                    dist = float(np.linalg.norm(positions[i] - positions[j]))
                    complete_g.add_edge(i, j, weight=dist)
            mst = nx.minimum_spanning_tree(complete_g)
            for u, v in mst.edges():
                if not self.graph.has_edge(u, v):
                    dist = float(np.linalg.norm(positions[u] - positions[v]))
                    self._add_quantum_edge(u, v, dist)

        self._update_node_states()

    def _add_quantum_edge(self, u: int, v: int, dist: float):
        """Initializes physical link parameters from fiber geometry and Beer-Lambert law."""
        nc = self.noise_cfg
        transmittance = compute_beer_lambert_transmittance(
            distance_km=dist,
            alpha_db_per_km=nc.fiber_attenuation_db_per_km,
            coupling_loss_db=nc.coupling_loss_db,
        )
        channel_loss = float(1.0 - transmittance)

        depol = float(
            np.clip(
                self.rng.uniform(nc.depol_prob_min, nc.depol_prob_max) + nc.depol_per_km * dist,
                1e-4,
                0.25,
            )
        )
        phase = float(
            np.clip(
                self.rng.uniform(nc.phase_damping_min, nc.phase_damping_max) + nc.phase_per_km * dist,
                1e-4,
                0.25,
            )
        )
        amp = float(
            np.clip(
                self.rng.uniform(nc.amp_damping_min, nc.amp_damping_max) + nc.amp_per_km * dist,
                1e-4,
                0.25,
            )
        )

        # Propagation time (km / c_fiber) + switching & repeater buffering latency
        prop_ms = dist / max(1.0, nc.speed_of_light_fiber_km_per_ms)
        switch_ms = float(self.rng.uniform(nc.node_switching_delay_min_ms, nc.node_switching_delay_max_ms))
        delay_ms = float(prop_ms + switch_ms)

        decoherence = float(self.rng.uniform(nc.decoherence_min, nc.decoherence_max))

        cptp = CPTPChannel(
            depol_prob=depol,
            phase_damping=phase,
            channel_loss=channel_loss,
            amp_damping=amp,
            distance_km=dist,
            alpha_db_per_km=nc.fiber_attenuation_db_per_km,
            coupling_loss_db=nc.coupling_loss_db,
            delay_ms=delay_ms,
            decoherence=decoherence,
        )
        fid = cptp.compute_link_fidelity()

        temp_feat = np.array(
            [
                float(np.clip(dist / 60.0, 0.0, 1.5)),
                float(np.clip(depol / 0.03, 0.0, 1.5)),
                float(np.clip(phase / 0.03, 0.0, 1.5)),
                float(np.clip(channel_loss, 0.0, 1.0)),
                float(np.clip(delay_ms / 30.0, 0.0, 1.5)),
                float(np.clip(decoherence / 0.15, 0.0, 1.5)),
            ],
            dtype=float,
        )
        drift_phi, drift_lam = self._compute_edge_drift(temp_feat)

        edge = QuantumEdge(
            u=u,
            v=v,
            distance_km=dist,
            depol_prob=depol,
            phase_damping=phase,
            amp_damping=amp,
            channel_loss=channel_loss,
            transmittance=transmittance,
            delay_ms=delay_ms,
            decoherence=decoherence,
            drift_phi=drift_phi,
            drift_lambda=drift_lam,
            fidelity=fid,
            weight_vector=np.array([fid, channel_loss, delay_ms, decoherence], dtype=float),
            feature_vector=temp_feat,
        )
        self.edges_data[(u, v)] = edge
        self.edges_data[(v, u)] = edge

        cost = self._compute_edge_cost(fid, channel_loss, delay_ms, decoherence)
        self.graph.add_edge(
            u,
            v,
            weight=cost,
            edge_obj=edge,
            fidelity=fid,
            loss=channel_loss,
            delay=delay_ms,
            distance_km=dist,
        )

    def _update_node_states(self):
        """Updates aggregated 6-dim node channel quality feature vector chi_i."""
        for u in self.graph.nodes():
            incident_edges = [self.edges_data[(u, v)] for v in self.graph.neighbors(u)]
            if incident_edges:
                self.nodes_data[u].channel_quality_vector = np.mean(
                    [e.feature_vector for e in incident_edges], axis=0
                )
            else:
                self.nodes_data[u].channel_quality_vector = np.zeros(self.net_cfg.qubits_per_node, dtype=float)

    def get_incident_edges(self, node_id: int) -> List[QuantumEdge]:
        """Returns physical QuantumEdge instances incident to node_id."""
        return [self.edges_data[(node_id, v)] for v in self.graph.neighbors(node_id)]

    def perturb_network_conditions(self, variability_scale: float = 0.002):
        """
        Applies dynamic temporal perturbations to physical fiber link noise and
        birefringence drift without altering geometric placement.
        """
        nc = self.noise_cfg
        for (u, v), edge in list(self.edges_data.items()):
            if u < v:
                d_depol = float(self.rng.normal(0.0, variability_scale))
                d_phase = float(self.rng.normal(0.0, variability_scale))
                d_amp = float(self.rng.normal(0.0, variability_scale * 0.6))

                edge.depol_prob = float(np.clip(edge.depol_prob + d_depol, nc.depol_prob_min * 0.5, 0.25))
                edge.phase_damping = float(np.clip(edge.phase_damping + d_phase, nc.phase_damping_min * 0.5, 0.25))
                edge.amp_damping = float(np.clip(edge.amp_damping + d_amp, nc.amp_damping_min * 0.5, 0.25))

                edge.drift_phi = float(edge.drift_phi + self.rng.normal(0.0, variability_scale * 2.0))
                edge.drift_lambda = float(edge.drift_lambda + self.rng.normal(0.0, variability_scale * 2.0))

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
                edge.fidelity = cptp.compute_link_fidelity()
                edge.update_vectors()

                cost = self._compute_edge_cost(
                    edge.fidelity, edge.channel_loss, edge.delay_ms, edge.decoherence
                )
                self.graph[u][v]["weight"] = cost
                self.graph[u][v]["fidelity"] = edge.fidelity
                self.graph[u][v]["loss"] = edge.channel_loss

        self._update_node_states()

    def get_edge(self, u: int, v: int) -> QuantumEdge:
        return self.edges_data[(u, v)]
