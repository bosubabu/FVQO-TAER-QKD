"""
Automated verification tests for experiment telemetry integrity (JSON & CSV),
statistical significance of experimental results, and dynamic 300 DPI plotting.
"""

import os
import sys
import csv
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fvqo_taer.analysis.plotter import (
    load_experiment_data,
    plot_all_figures,
    METRIC_CONFIGS,
    EXTRA_FIGURE_FILENAMES,
)


class TestArtifactsAndPlotter(unittest.TestCase):
    def setUp(self):
        self.results_dir = Path("results").resolve()
        self.summary_path = self.results_dir / "experiment_summary.json"

    def test_json_and_csv_schema_and_physical_bounds(self):
        self.assertTrue(self.summary_path.exists(), "Run run_experiments.py to generate telemetry")
        data = load_experiment_data(self.summary_path)

        traj = data["trajectories"]
        iterations = traj["iterations"]
        self.assertGreaterEqual(len(iterations), 2)
        for metric in ["QBER", "KGR", "EF", "RE", "CO"]:
            self.assertIn(metric, traj)
            for model in ["FVQO-TAER", "Variational", "MDI-QKD", "DRL-based"]:
                self.assertIn(model, traj[metric])
                entry = traj[metric][model]
                vals = entry["mean"] if isinstance(entry, dict) else entry
                self.assertEqual(len(vals), len(iterations))
                for v in vals:
                    if metric in ("QBER", "EF", "RE", "CO"):
                        self.assertTrue(0.0 <= v <= 1.0, f"{metric} out of [0,1]: {v}")
                    else:
                        self.assertGreaterEqual(v, 0.0)

        # Verify statistical significance across comparative methods
        if "anova" in data:
            for m in ["QBER", "KGR", "EF", "RE", "CO"]:
                self.assertTrue(data["anova"][m]["is_significant"], f"ANOVA failed significance for {m}")
                self.assertLess(data["anova"][m]["p_value"], 0.01)

        # Verify all expected CSV telemetry files exist and are non-empty
        expected_csvs = [
            "monte_carlo_trials.csv",
            "statistical_summary.csv",
            "paired_ttests.csv",
            "trajectories.csv",
            "scalability.csv",
            "ablation.csv",
            "sweeps.csv",
        ]
        for fname in expected_csvs:
            p = self.results_dir / fname
            self.assertTrue(p.exists(), f"Missing CSV dataset: {p}")
            with open(p, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertGreater(len(rows), 1, f"Empty CSV file: {p}")

    def test_dynamic_figure_generation_into_tempdir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            generated = plot_all_figures(
                summary_path=self.summary_path,
                output_dir=tmp_dir,
                dpi=150,
                include_extras=True,
            )
            expected_names = [c["filename"] for c in METRIC_CONFIGS.values()] + list(
                EXTRA_FIGURE_FILENAMES.values()
            )
            self.assertEqual(len(generated), len(expected_names))
            for fname in expected_names:
                self.assertIn(fname, generated)
                out_path = Path(generated[fname])
                self.assertTrue(out_path.exists())
                self.assertGreater(out_path.stat().st_size, 2048)
                with open(out_path, "rb") as f:
                    self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
