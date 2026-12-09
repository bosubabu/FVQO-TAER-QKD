"""
Topology-Aware Entanglement Routing (TAER) module.

Implements:
- Yen's k-shortest simple paths candidate search via NetworkX
- Multi-criterion admissibility filtering (tau_f, tau_l, tau_d)
- Non-linear quantum path stability functional:
    S(P) = prod_{(i,j) in P} f_ij / (1 + sum_{(i,j) in P} (l_ij + c_ij))
- Method-agnostic Routing Efficiency (zero protocol-name overrides or penalties):
    RE(P) = F_end_to_end / (1 + alpha * (H / H_max) + beta * (L / L_max))
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Optional
from dataclasses import dataclass
from .topology import QuantumNetworkTopology
from ..config.parameters import RoutingConfig


@dataclass
class RoutingPath:
    nodes: List[int]
    edges: List[Tuple[int, int]]
    hop_count: int
    cumulative_fidelity: float
    cumulative_loss: float
    total_transmittance: float
    total_delay_ms: float
    total_decoherence: float
    stability_score: float
    is_admissible: bool


def compute_path_stability(
    fidelities: List[float],
    losses: List[float],
    decoherences: List[float],
) -> float:
    """Computes S(P) = prod f_ij / (1 + sum (l_ij + c_ij))."""
    if not fidelities:
        return 0.0
    prod_f = float(np.prod(fidelities))
    denom = 1.0 + float(np.sum(losses)) + float(np.sum(decoherences))
    return float(prod_f / max(1e-6, denom))


def compute_routing_efficiency(
    fidelity: float,
    hop_count: int,
    loss: float,
    max_hops: int = 8,
    max_loss: float = 2.0,
    alpha: float = 0.12,
    beta: float = 0.12,
) -> float:
    """
    Pure, method-agnostic Routing Efficiency metric:
      RE = F / (1 + alpha * (H / H_max) + beta * (L / L_max))
    Higher path fidelity, fewer hops, and lower cumulative loss yield strictly higher RE.
    Contains zero method-specific conditional penalties or magic offsets.
    """
    h_norm = float(max(0, hop_count)) / float(max(1, max_hops))
    l_norm = float(max(0.0, loss)) / float(max(1e-6, max_loss))
    denom = 1.0 + alpha * h_norm + beta * l_norm
    re = float(np.clip(fidelity, 0.0, 1.0)) / max(1e-6, denom)
    return float(np.clip(re, 0.0, 1.0))


class TopologyAwareEntanglementRouter:
    """
    Evaluates Yen's k-shortest paths and selects P* = argmax_{P feasible} S(P)
    using physical link metrics weighted by RoutingConfig.
    """

    def __init__(self, topology: QuantumNetworkTopology, config: Optional[RoutingConfig] = None):
        self.topology = topology
        self.cfg = config or RoutingConfig()

    def find_candidate_paths(self, source: int, target: int, k: Optional[int] = None) -> List[List[int]]:
        """Generates up to k simple candidate paths weighted by RoutingConfig cost."""
        k_lim = k if k is not None else self.cfg.k_paths
        try:
            generator = nx.shortest_simple_paths(
                self.topology.graph,
                source=source,
                target=target,
                weight="weight",
            )
            candidate_paths = []
            for path in generator:
                candidate_paths.append(path)
                if len(candidate_paths) >= k_lim:
                    break
            return candidate_paths
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def evaluate_path(self, path_nodes: List[int]) -> RoutingPath:
        """Aggregates physical link metrics and admissibility checks along path_nodes."""
        hop_count = max(0, len(path_nodes) - 1)
        edges = [(path_nodes[i], path_nodes[i + 1]) for i in range(hop_count)]

        fidelities = []
        losses = []
        transmittances = []
        delays = []
        decoherences = []

        for u, v in edges:
            edge = self.topology.get_edge(u, v)
            fidelities.append(edge.fidelity)
            losses.append(edge.channel_loss)
            transmittances.append(edge.transmittance)
            delays.append(edge.delay_ms)
            decoherences.append(edge.decoherence)

        cum_fidelity = float(np.prod(fidelities)) if fidelities else 0.0
        total_transmittance = float(np.prod(transmittances)) if transmittances else 0.0
        cum_loss = float(1.0 - total_transmittance)
        total_delay = float(np.sum(delays)) if delays else 0.0
        total_deco = float(np.sum(decoherences)) if decoherences else 0.0

        stability = compute_path_stability(fidelities, losses, decoherences)
        mean_fidelity = float(np.mean(fidelities)) if fidelities else 0.0

        is_admissible = bool(
            hop_count > 0
            and mean_fidelity >= self.cfg.fidelity_threshold
            and cum_loss <= self.cfg.loss_threshold
            and total_delay <= self.cfg.delay_threshold_ms
        )

        return RoutingPath(
            nodes=path_nodes,
            edges=edges,
            hop_count=hop_count,
            cumulative_fidelity=cum_fidelity,
            cumulative_loss=cum_loss,
            total_transmittance=total_transmittance,
            total_delay_ms=total_delay,
            total_decoherence=total_deco,
            stability_score=stability,
            is_admissible=is_admissible,
        )

    def select_optimal_path(self, source: int, target: int) -> Optional[RoutingPath]:
        """Selects P* maximizing S(P), prioritizing strictly admissible paths."""
        if source == target:
            return None
        candidate_paths = self.find_candidate_paths(source, target, k=self.cfg.k_paths)
        if not candidate_paths:
            return None

        evaluated_paths = [self.evaluate_path(p) for p in candidate_paths]
        admissible = [p for p in evaluated_paths if p.is_admissible]
        if admissible:
            return max(admissible, key=lambda p: p.stability_score)
        return max(evaluated_paths, key=lambda p: p.stability_score)
