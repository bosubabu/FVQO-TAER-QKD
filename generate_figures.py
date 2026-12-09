#!/usr/bin/env python3
"""
Publication Figure Generator for FVQO-TAER Multi-Hop Dynamic Quantum Network Simulation.

ZERO HARDCODED NUMBERS IN PLOTS:
All trajectories, 95% confidence bands, scalability trends, ablation comparisons,
and Beer-Lambert distance sweeps are dynamically loaded from results/experiment_summary.json.
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fvqo_taer.analysis.plotter import (
    plot_all_figures,
    METRIC_CONFIGS,
    MODEL_VISUAL_STYLES,
    EXTRA_FIGURE_FILENAMES,
)


def verify_generated_figures(generated: dict, expected_dpi: int = 300):
    """Confirms on-disk existence and non-zero size of all generated figures."""
    print(f"\n{'='*75}")
    print("VERIFICATION OF GENERATED ARTIFACTS ON DISK")
    print(f"{'='*75}")

    all_verified = True
    for fname, target in generated.items():
        path = Path(target)
        if not path.exists():
            print(f" [FAIL] Missing expected figure: {path}")
            all_verified = False
            continue

        size_kb = path.stat().st_size / 1024.0
        if size_kb == 0:
            print(f" [FAIL] Figure is empty (0 KB): {path}")
            all_verified = False
            continue

        print(f" [PASS] {fname:<40} | Size: {size_kb:6.1f} KB | DPI: {expected_dpi}")

    print(f"{'='*75}")
    if all_verified:
        print(f" [ALL PASS] All {len(generated)} figures successfully verified on disk.")
    else:
        print(" [ERROR] One or more figures failed verification.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Dynamic Publication Figure Generator for FVQO-TAER"
    )
    parser.add_argument(
        "--summary-path",
        type=str,
        default=str(PROJECT_ROOT / "results" / "experiment_summary.json"),
        help="Path to results/experiment_summary.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "figures"),
        help="Target output directory for PNG figures",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution in dots per inch (default: 300)",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary_path).resolve()
    output_dir = Path(args.output_dir).resolve()

    print("\n" + "#" * 75)
    print("FVQO-TAER PUBLICATION FIGURE GENERATOR (100% ORGANIC TELEMETRY)")
    print(f"Models: {', '.join(MODEL_VISUAL_STYLES.keys())}")
    all_fnames = [c["filename"] for c in METRIC_CONFIGS.values()] + list(EXTRA_FIGURE_FILENAMES.values())
    print(f"Figures: {', '.join(all_fnames)}")
    print("#" * 75)

    generated = plot_all_figures(
        summary_path=summary_path,
        output_dir=output_dir,
        dpi=args.dpi,
        include_extras=True,
    )
    verify_generated_figures(generated, expected_dpi=args.dpi)


if __name__ == "__main__":
    main()
