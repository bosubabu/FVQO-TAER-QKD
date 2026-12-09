"""
Comprehensive unit test suite verifying quantum physics, CPTP Kraus completeness,
singular-safe Uhlmann fidelity, zero warnings, Beer-Lambert distance/noise monotonicity,
exact Qiskit VQC parameter-shift equivalence, baselines, and statistical bounds.
"""

import sys
import os
import unittest
import warnings
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qiskit.quantum_info import DensityMatrix, Kraus
from fvqo_taer.quantum.circuits import (
    get_bell_density_matrix,
    VariationalQuantumCircuit,
    QuantumFeatureEncoder,
)
from fvqo_taer.quantum.channels import (
    create_depolarizing_kraus,
    create_phase_damping_kraus,
    create_amplitude_damping_kraus,
    verify_trace_preservation,
    lift_to_two_qubits,
    CPTPChannel,
    compute_beer_lambert_transmittance,
    uhlmann_fidelity,
)
from fvqo_taer.quantum.stabilizers import (
    compute_von_neumann_entropy,
    UnitaryCounterRotation,
    AdaptiveQuantumStabilizer,
)
from fvqo_taer.quantum.measurement import (
    DualBasisPOVMSampler,
    distill_secure_key_shor_preskill,
    binary_entropy,
)
from fvqo_taer.network.topology import QuantumNetworkTopology
from fvqo_taer.network.routing import (
    TopologyAwareEntanglementRouter,
    compute_routing_efficiency,
)
from fvqo_taer.protocols.federated import FederatedQuantumOptimizer
from fvqo_taer.protocols.key_exchange import MultiHopQKDProtocol
from fvqo_taer.baselines.drl_routing import DRLRoutingBaseline
from fvqo_taer.baselines.mdi_qkd import MDIQKDBaseline
from fvqo_taer.baselines.variational_qkd import VariationalQKDBaseline
from fvqo_taer.analysis.statistics import compute_metric_summary, compute_anova_analysis, compute_paired_ttest
from fvqo_taer.config.parameters import FVQOTAERConfig


class TestPhysics(unittest.TestCase):
    def test_bell_state_maximally_entangled(self):
        rho = get_bell_density_matrix()
        self.assertTrue(rho.is_valid())
        self.assertAlmostEqual(float(np.real(rho.purity())), 1.0, places=6)
        self.assertAlmostEqual(compute_von_neumann_entropy(rho), 0.0, places=5)

    def test_kraus_trace_preservation_and_qiskit_cptp(self):
        for p_d in [0.005, 0.02, 0.08, 0.12]:
            ops = create_depolarizing_kraus(p_d)
            self.assertTrue(verify_trace_preservation(ops))
            self.assertTrue(Kraus(ops).is_cptp())
        for q_d in [0.01, 0.04, 0.10]:
            ops = create_phase_damping_kraus(q_d)
            self.assertTrue(verify_trace_preservation(ops))
            self.assertTrue(Kraus(ops).is_cptp())
        for l_loss in [0.02, 0.10, 0.25]:
            ops = create_amplitude_damping_kraus(l_loss)
            self.assertTrue(verify_trace_preservation(ops))
            self.assertTrue(Kraus(ops).is_cptp())

        kraus_2q = lift_to_two_qubits(create_depolarizing_kraus(0.08), target_qubit=1)
        self.assertTrue(verify_trace_preservation(kraus_2q))
        self.assertTrue(Kraus(kraus_2q).is_cptp())

    def test_singular_safe_uhlmann_fidelity_zero_warnings(self):
        bell = get_bell_density_matrix()
        pure_zero = DensityMatrix(np.diag([1.0, 0.0, 0.0, 0.0]))
        max_mixed = DensityMatrix(np.eye(4, dtype=complex) / 4.0)
        degraded = CPTPChannel(depol_prob=0.05, phase_damping=0.04, channel_loss=0.08).evolve(bell)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            self.assertAlmostEqual(uhlmann_fidelity(bell, bell), 1.0, places=6)
            self.assertAlmostEqual(uhlmann_fidelity(pure_zero, pure_zero), 1.0, places=6)
            self.assertAlmostEqual(uhlmann_fidelity(bell, max_mixed), 0.25, places=6)
            f1 = uhlmann_fidelity(bell, degraded)
            f2 = uhlmann_fidelity(degraded, bell)
            self.assertGreater(f1, 0.0)
            self.assertLess(f1, 1.0)
            self.assertAlmostEqual(f1, f2, places=7)
            self.assertEqual(len(caught), 0)

    def test_sequential_cptp_channel_evolution(self):
        rho_0 = get_bell_density_matrix()
        channel = CPTPChannel(depol_prob=0.04, phase_damping=0.03, channel_loss=0.08)
        rho_noisy = channel.evolve(rho_0, target_qubit=1)
        self.assertTrue(rho_noisy.is_valid())
        self.assertAlmostEqual(float(np.real(np.trace(rho_noisy.data))), 1.0, places=6)
        fid = uhlmann_fidelity(rho_0, rho_noisy)
        self.assertGreater(fid, 0.70)
        self.assertLess(fid, 1.0)

    def test_unitary_counter_rotation_and_stabilization(self):
        for phi in [0.1, -0.5, 1.2]:
            for lam in [0.05, -0.3, 0.8]:
                cr = UnitaryCounterRotation(phi=phi, lambda_val=lam)
                s1 = cr.get_matrix_1q()
                s2 = cr.get_matrix_2q(target_qubit=1)
                self.assertTrue(np.allclose(s1.conj().T @ s1, np.eye(2), atol=1e-6))
                self.assertTrue(np.allclose(s2.conj().T @ s2, np.eye(4), atol=1e-6))

        rho_0 = get_bell_density_matrix()
        # Coherent drift + mixed noise triggers stabilizer and strictly recovers fidelity
        noisy = CPTPChannel(depol_prob=0.12, phase_damping=0.10, channel_loss=0.25).evolve(rho_0)
        drifted = UnitaryCounterRotation(phi=0.35, lambda_val=-0.20).apply(noisy)
        f_before = uhlmann_fidelity(rho_0, drifted)

        stab = AdaptiveQuantumStabilizer(entropy_threshold=0.22, target_fidelity=0.965)
        rho_stab, _, f_post, was_stab = stab.stabilize(drifted, target_qubit=1)
        self.assertTrue(was_stab)
        self.assertTrue(rho_stab.is_valid())
        self.assertAlmostEqual(float(np.real(np.trace(rho_stab.data))), 1.0, places=6)
        self.assertGreaterEqual(f_post, f_before)

    def test_vqc_qiskit_equivalence_and_parameter_shift_exactness(self):
        encoder = QuantumFeatureEncoder(num_qubits=6, depth=8)
        rng = np.random.default_rng(7)
        theta = rng.normal(0.0, 0.4, size=encoder.num_params)
        x = np.array([0.2, 0.4, 0.1, 0.5, 0.3, 0.6])

        sv_qiskit = encoder.evolve_statevector_qiskit(theta, x).data
        sv_fast = encoder.evolve_statevector_batch(theta[None, :], x)[0]
        self.assertTrue(np.allclose(sv_qiskit, sv_fast, atol=1e-12))

        vqc = VariationalQuantumCircuit(num_qubits=6, depth=8, seed=7)
        bell = get_bell_density_matrix()
        noisy_rho = UnitaryCounterRotation(0.2, -0.1).apply(bell)

        idx_subset = np.array([0, 5, 17, 42, 73])
        grad_ps = vqc.compute_gradient_parameter_shift(
            x=x, sample_indices=idx_subset, noisy_rho=noisy_rho, reg_alpha=0.001
        )
        self.assertEqual(len(grad_ps), 96)
        self.assertTrue(np.any(np.abs(grad_ps[idx_subset]) > 1e-4))

        # Finite-difference gradient verification against analytical cost gradient
        eps = 1e-5
        for j in idx_subset:
            tp = vqc.theta.copy()
            tm = vqc.theta.copy()
            tp[j] += eps
            tm[j] -= eps
            fd = (
                vqc.compute_cost(tp, x, reg_alpha=0.001, noisy_rho=noisy_rho)
                - vqc.compute_cost(tm, x, reg_alpha=0.001, noisy_rho=noisy_rho)
            ) / (2.0 * eps)
            self.assertAlmostEqual(grad_ps[j], fd, places=4)

    def test_dual_basis_povm_and_shor_preskill_threshold(self):
        rho_0 = get_bell_density_matrix()
        sampler = DualBasisPOVMSampler(shots=2000, p_z_basis=0.82, seed=42)
        res = sampler.sample(rho_0)

        self.assertEqual(res["total_shots"], 2000)
        self.assertGreater(res["sifted_shots"], 1000)
        self.assertLessEqual(res["qber"], 0.02)

        k_sec, r = distill_secure_key_shor_preskill(res["sifted_shots"], res["qber_z"], res["qber_x"])
        self.assertGreater(k_sec, 1000)
        self.assertGreater(r, 0.90)

        # Genuine Shor-Preskill security cutoff above ~9.7% symmetric QBER
        self.assertAlmostEqual(binary_entropy(0.5), 1.0, places=6)
        k_zero, r_zero = distill_secure_key_shor_preskill(1500, 0.12, 0.12, f_ec=1.18)
        self.assertEqual(k_zero, 0)
        self.assertEqual(r_zero, 0.0)

    def test_distance_and_noise_monotonicity(self):
        bell = get_bell_density_matrix()
        dists = [5.0, 15.0, 25.0, 40.0]
        trans_list, dist_fids = [], []
        for d in dists:
            t = compute_beer_lambert_transmittance(d, alpha_db_per_km=0.08, coupling_loss_db=0.25)
            trans_list.append(t)
            ch = CPTPChannel(
                depol_prob=0.004 + 0.0002 * d,
                phase_damping=0.004 + 0.0002 * d,
                amp_damping=0.002 + 0.0001 * d,
                distance_km=d,
            )
            dist_fids.append(uhlmann_fidelity(bell, ch.evolve(bell)))

        for i in range(len(dists) - 1):
            self.assertGreater(trans_list[i], trans_list[i + 1])
            self.assertGreater(dist_fids[i], dist_fids[i + 1])

        noise_vals = [0.005, 0.02, 0.06, 0.12]
        noise_fids, noise_qbers = [], []
        for p in noise_vals:
            ch = CPTPChannel(depol_prob=p, phase_damping=p, amp_damping=0.5 * p)
            rho = ch.evolve(bell)
            noise_fids.append(uhlmann_fidelity(bell, rho))
            noise_qbers.append(DualBasisPOVMSampler(shots=3000, seed=10).sample(rho)["qber"])

        for i in range(len(noise_vals) - 1):
            self.assertGreater(noise_fids[i], noise_fids[i + 1])
            self.assertLess(noise_qbers[i], noise_qbers[i + 1])

    def test_topology_aware_routing_and_method_agnostic_re(self):
        cfg = FVQOTAERConfig()
        cfg.network.num_nodes = 15
        topo = QuantumNetworkTopology(cfg.network, cfg.noise, cfg.routing, seed=42)
        router = TopologyAwareEntanglementRouter(topo, config=cfg.routing)
        opt_path = router.select_optimal_path(0, 5)
        self.assertIsNotNone(opt_path)
        self.assertGreaterEqual(opt_path.hop_count, 1)
        self.assertGreater(opt_path.stability_score, 0.0)
        self.assertTrue(0.0 <= opt_path.cumulative_fidelity <= 1.0)
        re = compute_routing_efficiency(opt_path.cumulative_fidelity, opt_path.hop_count, opt_path.cumulative_loss)
        self.assertTrue(0.0 <= re <= 1.0)

    def test_federated_convergence_and_full_protocols_bounds(self):
        cfg = FVQOTAERConfig()
        cfg.network.num_nodes = 12
        topo = QuantumNetworkTopology(cfg.network, cfg.noise, cfg.routing, seed=42)

        fed = FederatedQuantumOptimizer(topo, config=cfg.federated, seed=42)
        fid_r0 = fed.evaluate_network_fidelity()
        res_r = None
        for r in range(1, 6):
            res_r = fed.run_round(r, edges_per_client=1, evaluate_val=(r == 5))
        self.assertGreater(res_r.elapsed_sec, 0.0)
        self.assertGreater(res_r.comm_bytes, 0.0)
        self.assertGreaterEqual(res_r.validation_fidelity, fid_r0 - 0.02)

        router = TopologyAwareEntanglementRouter(topo, config=cfg.routing)
        path = router.select_optimal_path(0, 8)
        protocol = MultiHopQKDProtocol(topo, config=cfg, seed=42)
        r_fvqo = protocol.execute_transmission(path, vqc=fed.get_global_model(), enable_stabilization=True, shots=3000)
        r_var = VariationalQKDBaseline(topo, cfg, seed=42).execute_session(0, 8, shots=3000, local_steps=5)
        r_mdi = MDIQKDBaseline(topo, cfg, seed=42).execute_session(0, 8, shots=3000)
        r_drl = DRLRoutingBaseline(topo, cfg, seed=42).execute_session(0, 8, shots=3000, train_episodes=5)

        for res in [r_fvqo, r_var, r_mdi, r_drl]:
            self.assertTrue(0.0 <= res.qber <= 1.0)
            self.assertTrue(0.0 <= res.entanglement_fidelity <= 1.0)
            self.assertTrue(0.0 <= res.routing_efficiency <= 1.0)
            self.assertTrue(0.0 <= res.communication_overhead <= 1.0)
            self.assertGreaterEqual(res.key_generation_rate, 0.0)
            self.assertGreater(res.compute_latency_ms, 0.0)

    def test_statistical_pipeline_sanity(self):
        rng = np.random.default_rng(123)
        a = rng.normal(0.95, 0.01, size=30)
        b = rng.normal(0.85, 0.02, size=30)
        c = rng.normal(0.75, 0.03, size=30)
        s = compute_metric_summary(a, "MethodA")
        self.assertLess(s.ci_lower, s.mean)
        self.assertGreater(s.ci_upper, s.mean)
        av = compute_anova_analysis({"A": a, "B": b, "C": c}, "EF")
        self.assertTrue(av.is_significant)
        pt = compute_paired_ttest(a, b, "EF", "MethodB")
        self.assertTrue(pt.is_significant)
        self.assertLess(pt.p_value, 0.01)


if __name__ == "__main__":
    unittest.main()
