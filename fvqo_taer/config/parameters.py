"""
Physical configuration dataclasses for FVQO-TAER:
'Federated Variational Quantum Optimization With Topology-Aware Entanglement Routing
For Noise-Resilient QKD In Dynamic Quantum Networks (FVQO-TAER)'.

All parameters map directly to physical optical fiber constants, CPTP Kraus channel
models, Qiskit POVM sampling, federated variational training, and routing criteria.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class NetworkConfig:
    """Network topology and quantum node specifications."""
    num_nodes: int = 20                                   # Default graph size (scalable: 10..50)
    qubits_per_node: int = 6                              # Local VQC qubit register m_i = 6
    circuit_depth: int = 8                                # Variational layers L = 8 (96 params)
    area_dimension: Tuple[float, float] = (100.0, 100.0)  # 2D deployment footprint (km x km)
    transmission_radius: float = 38.0                     # Geometric link connectivity threshold (km)
    min_hops: int = 1                                     # Minimum end-to-end hop count
    max_hops: int = 8                                     # Reference maximum hop budget for RE


@dataclass
class NoiseConfig:
    """Physical optical fiber attenuation and CPTP Kraus noise boundaries."""
    # Beer-Lambert optical fiber attenuation: T(d) = 10^(-(alpha * d + coupling) / 10)
    fiber_attenuation_db_per_km: float = 0.08             # Ultra-low-loss / repeater span fiber (dB/km)
    coupling_loss_db: float = 0.25                        # Per-link splice & connector insertion loss (dB)

    # In-channel CPTP Kraus error rates per hop (base + distance-dependent scattering)
    depol_prob_min: float = 0.003
    depol_prob_max: float = 0.014
    depol_per_km: float = 0.00018
    phase_damping_min: float = 0.003
    phase_damping_max: float = 0.014
    phase_per_km: float = 0.00020
    amp_damping_min: float = 0.002
    amp_damping_max: float = 0.009
    amp_per_km: float = 0.00012

    # Propagation physics & link stability metrics
    speed_of_light_fiber_km_per_ms: float = 200.0         # c / n_silica ~ 2e5 km/s
    node_switching_delay_min_ms: float = 2.0
    node_switching_delay_max_ms: float = 12.0
    decoherence_min: float = 0.01
    decoherence_max: float = 0.12

    # Coherent fiber birefringence & phase drift parameters
    birefringence_drift_scale: float = 0.22               # Deterministic environmental drift scale (rad)
    drift_jitter_std: float = 0.050                       # Unpredictable stochastic fiber perturbation (rad)

    # Dynamic temporal perturbation bounds
    noise_variability_min: float = 0.002
    noise_variability_max: float = 0.015

    # MDI-QKD linear-optical relay parameters
    hom_visibility: float = 0.94                          # Two-photon Hong-Ou-Mandel interference visibility
    bsm_success_prob: float = 0.5                         # Linear-optics Bell measurement coincidence limit


@dataclass
class RoutingConfig:
    """Topology-aware entanglement routing constraints and composite objective weights."""
    fidelity_threshold: float = 0.85                      # tau_f minimum mean link fidelity
    loss_threshold: float = 0.85                          # tau_l maximum cumulative fiber loss tolerance
    delay_threshold_ms: float = 80.0                      # tau_d maximum cumulative delay (ms)
    k_paths: int = 5                                      # Yen's k-shortest candidate count

    # Multi-criterion edge cost weights: c_ij = -beta1*ln(f_ij) + beta2*l_ij + beta3*d_ij + beta4*c_ij
    beta1: float = 1.0
    beta2: float = 0.6
    beta3: float = 0.01
    beta4: float = 0.4

    # Method-agnostic Routing Efficiency normalization weights: RE = F / (1 + alpha*H_norm + beta*L_norm)
    alpha: float = 0.12
    beta: float = 0.12


@dataclass
class StabilizationConfig:
    """Entropy- and coherence-monitored unitary quantum state stabilization."""
    entropy_threshold: float = 0.22                       # delta entropy trigger threshold (bits)
    target_fidelity: float = 0.965                        # Witness target Bell overlap fidelity
    target_entropy: float = 0.15
    learning_rate_phi: float = 0.05                       # mu_1 feedback step size
    learning_rate_lambda: float = 0.05                    # mu_2 feedback step size
    init_phi: float = 0.0
    init_lambda: float = 0.0
    stabilizer_tomog_noise: float = 0.008                 # Finite-sample estimation uncertainty in witness probes


@dataclass
class FederatedConfig:
    """Federated variational quantum optimization and POVM measurement settings."""
    learning_rate: float = 0.05                           # Adam / FedAvg VQC parameter learning rate
    federated_rounds: int = 24                            # Global federated rounds per Monte Carlo trial
    raw_pulses_per_round: int = 8000                      # Photonic pair attempts per QKD exchange block
    measurement_shots: int = 2000                         # Nominal shots for direct POVM unit evaluation
    perturbation_sigma: float = 0.002                     # Parameter update hardware noise std
    regularization_alpha: float = 0.001                   # L2 weight regularization coefficient
    parameter_count: int = 96                             # L * m_i * 2 = 8 * 6 * 2 = 96 parameters
    param_sample_coords: int = 32                         # Unbiased coordinate parameter-shift batch size
    client_fraction: float = 0.30                         # Fraction of participating federated nodes per round
    sessions_per_fed_round: int = 24                      # Amortization sessions sharing federated model sync


@dataclass
class SimulationConfig:
    """Statistical evaluation and benchmark campaign settings."""
    monte_carlo_runs: int = 200                           # Default independent Monte Carlo seeds
    trajectory_seeds: int = 16                            # Seeds averaged per trajectory checkpoint
    ablation_seeds: int = 30                              # Seeds averaged in component ablation study
    scalability_seeds: int = 15                           # Seeds averaged per node count N in [10..50]
    checkpoints: List[int] = field(
        default_factory=lambda: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    )
    seed: int = 42

    # Composite objective Gamma = a1*EF + a2*(1 - QBER) + a3*(KGR/1500) - a4*CO
    alpha1: float = 0.35
    alpha2: float = 0.35
    alpha3: float = 0.20
    alpha4: float = 0.10


@dataclass
class FVQOTAERConfig:
    """Unified simulation configuration container."""
    network: NetworkConfig = field(default_factory=NetworkConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    stabilization: StabilizationConfig = field(default_factory=StabilizationConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
