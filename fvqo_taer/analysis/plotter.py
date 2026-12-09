"""
Scientific Plotting Module for FVQO-TAER Experimental Results.

ZERO HARDCODED NUMBERS:
Every curve, shaded 95% CI band, scalability point, ablation bar, and distance/noise
sweep is dynamically read from results/experiment_summary.json.

Generates 300 DPI publication-grade figures matching IEEE/SCI standards:
- fig2_qber_vs_iterations.png
- fig3_kgr_vs_iterations.png
- fig4_ef_vs_iterations.png
- fig5_re_vs_iterations.png
- fig6_co_vs_iterations.png
- fig7_scalability_vs_nodes.png
- fig8_ablation_and_distance_sweep.png
"""

import os
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_fvqo"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_VISUAL_STYLES: Dict[str, Dict[str, Any]] = {
    "Proposed FVQO-TAER": {
        "json_aliases": ["FVQO-TAER", "Proposed FVQO-TAER", "fvqo", "FVQO_TAER"],
        "marker": "o",
        "color": "#1A56B2",
        "linestyle": "-",
        "linewidth": 2.2,
        "markersize": 7.5,
        "markeredgecolor": "#0D3A7A",
        "markeredgewidth": 1.0,
        "zorder": 10,
    },
    "Variational QKD Model": {
        "json_aliases": ["Variational", "Variational QKD Model", "variational", "VQC"],
        "marker": "s",
        "color": "#D95F02",
        "linestyle": "--",
        "linewidth": 1.8,
        "markersize": 6.5,
        "markeredgecolor": "#993D00",
        "markeredgewidth": 1.0,
        "zorder": 9,
    },
    "MDI-QKD System": {
        "json_aliases": ["MDI-QKD", "MDI-QKD System", "mdi_qkd", "MDI"],
        "marker": "^",
        "color": "#1B9E77",
        "linestyle": "-.",
        "linewidth": 1.8,
        "markersize": 7.0,
        "markeredgecolor": "#0E664C",
        "markeredgewidth": 1.0,
        "zorder": 8,
    },
    "DRL-based QKD Routing": {
        "json_aliases": ["DRL-based", "DRL-based QKD Routing", "drl_based", "DRL"],
        "marker": "D",
        "color": "#7570B3",
        "linestyle": ":",
        "linewidth": 1.8,
        "markersize": 6.0,
        "markeredgecolor": "#48437D",
        "markeredgewidth": 1.0,
        "zorder": 7,
    },
}

METRIC_CONFIGS: Dict[str, Dict[str, str]] = {
    "QBER": {
        "filename": "fig2_qber_vs_iterations.png",
        "title": "Quantum Bit Error Rate (QBER) vs. Iterations",
        "ylabel": "Quantum Bit Error Rate (QBER)",
        "xlabel": "Optimization / Protocol Iterations",
    },
    "KGR": {
        "filename": "fig3_kgr_vs_iterations.png",
        "title": "Key Generation Rate (KGR) vs. Iterations",
        "ylabel": "Key Generation Rate (KGR) [bits/round]",
        "xlabel": "Optimization / Protocol Iterations",
    },
    "EF": {
        "filename": "fig4_ef_vs_iterations.png",
        "title": r"Entanglement Fidelity ($\mathcal{F}$) vs. Iterations",
        "ylabel": r"Entanglement Fidelity ($\mathcal{F}$)",
        "xlabel": "Optimization / Protocol Iterations",
    },
    "RE": {
        "filename": "fig5_re_vs_iterations.png",
        "title": r"Routing Efficiency ($\eta_{\mathrm{route}}$) vs. Iterations",
        "ylabel": r"Routing Efficiency ($\eta_{\mathrm{route}}$)",
        "xlabel": "Optimization / Protocol Iterations",
    },
    "CO": {
        "filename": "fig6_co_vs_iterations.png",
        "title": r"Communication Overhead ($\Omega$) vs. Iterations",
        "ylabel": r"Communication Overhead ($\Omega$)",
        "xlabel": "Optimization / Protocol Iterations",
    },
}

EXTRA_FIGURE_FILENAMES = {
    "SCALABILITY": "fig7_scalability_vs_nodes.png",
    "ABLATION_SWEEP": "fig8_ablation_and_distance_sweep.png",
}


def load_experiment_data(json_path: Union[str, Path]) -> Dict[str, Any]:
    """Dynamically loads and validates experiment_summary.json."""
    path = Path(json_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Experiment summary file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "trajectories" not in data:
        raise KeyError(
            f"Missing 'trajectories' root key in {path}. Available: {list(data.keys())}"
        )
    if "iterations" not in data["trajectories"]:
        raise KeyError(f"Missing 'iterations' checkpoint array in trajectories of {path}.")

    return data


def resolve_model_data(
    metric_data: Dict[str, Any], canonical_name: str
) -> Tuple[List[float], Optional[List[float]], Optional[List[float]]]:
    """
    Extracts (mean_vals, ci_lower, ci_upper) for a canonical model name.
    Supports both list[float] format and dict {'mean': ..., 'ci_lower': ..., 'ci_upper': ...}.
    """
    raw = None
    if canonical_name in metric_data:
        raw = metric_data[canonical_name]
    else:
        aliases = MODEL_VISUAL_STYLES[canonical_name]["json_aliases"]
        for alias in aliases:
            if alias in metric_data:
                raw = metric_data[alias]
                break
        if raw is None:
            norm_keys = {k.lower().strip(): k for k in metric_data.keys()}
            for alias in aliases:
                if alias.lower().strip() in norm_keys:
                    raw = metric_data[norm_keys[alias.lower().strip()]]
                    break

    if raw is None:
        raise KeyError(
            f"Model '{canonical_name}' not found in metric keys: {list(metric_data.keys())}"
        )

    if isinstance(raw, dict):
        mean_vals = [float(x) for x in raw["mean"]]
        ci_low = [float(x) for x in raw["ci_lower"]] if "ci_lower" in raw else None
        ci_high = [float(x) for x in raw["ci_upper"]] if "ci_upper" in raw else None
        return mean_vals, ci_low, ci_high

    return [float(x) for x in raw], None, None


def apply_ieee_style():
    """Configures global matplotlib rcParams for IEEE/SCI publication quality."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "axes.labelsize": 11.5,
        "axes.labelweight": "bold",
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "legend.fontsize": 9.8,
        "figure.titlesize": 13.0,
        "figure.autolayout": False,
    })


def plot_single_metric_trajectory(
    iterations: List[int],
    metric_data: Dict[str, Any],
    metric_key: str,
    output_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Renders a 300 DPI metric trajectory plot with shaded 95% CI bands when present."""
    apply_ieee_style()
    cfg = METRIC_CONFIGS[metric_key]

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=dpi)
    all_vals: List[float] = []

    for canonical_name, style in MODEL_VISUAL_STYLES.items():
        y_vals, ci_low, ci_high = resolve_model_data(metric_data, canonical_name)
        if len(y_vals) != len(iterations):
            raise ValueError(
                f"Dimension mismatch for {canonical_name}: {len(y_vals)} vs {len(iterations)} iterations."
            )
        all_vals.extend(y_vals)

        ax.plot(
            iterations,
            y_vals,
            label=canonical_name,
            marker=style["marker"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            markersize=style["markersize"],
            markeredgecolor=style["markeredgecolor"],
            markeredgewidth=style["markeredgewidth"],
            zorder=style["zorder"],
        )

        if ci_low is not None and ci_high is not None and len(ci_low) == len(iterations):
            all_vals.extend(ci_low)
            all_vals.extend(ci_high)
            ax.fill_between(
                iterations,
                ci_low,
                ci_high,
                color=style["color"],
                alpha=0.14,
                linewidth=0.0,
                zorder=style["zorder"] - 5,
            )

    ax.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.6, color="#AAAAAA")
    ax.set_title(cfg["title"], pad=12)
    ax.set_xlabel(cfg["xlabel"], labelpad=8)
    ax.set_ylabel(cfg["ylabel"], labelpad=8)

    iter_min, iter_max = min(iterations), max(iterations)
    iter_step = iterations[1] - iterations[0] if len(iterations) > 1 else 10
    ax.set_xlim(iter_min - iter_step * 0.35, iter_max + iter_step * 0.35)
    ax.set_xticks(iterations)

    if all_vals:
        y_min, y_max = float(min(all_vals)), float(max(all_vals))
        y_range = y_max - y_min
        pad_bot = max(y_range * 0.12, 1e-4)
        pad_top = max(y_range * 0.38, 1e-4)
        ax.set_ylim(y_min - pad_bot, y_max + pad_top)

    ax.tick_params(direction="in", length=5, width=1.0, colors="#333333", which="major", top=True, right=True)
    ax.legend(
        loc="best",
        frameon=True,
        framealpha=0.92,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        fancybox=True,
        borderaxespad=0.8,
    )

    fig.tight_layout()
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_scalability_figure(
    scalability_data: Dict[str, Dict[str, Any]],
    output_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Renders 4-panel scalability analysis across network sizes N in [10, 20, 30, 40, 50]."""
    apply_ieee_style()
    node_keys = sorted(scalability_data.keys(), key=lambda x: int(x))
    nodes = [int(k) for k in node_keys]

    ef_means = [float(scalability_data[k]["fidelity"]) for k in node_keys]
    re_means = [float(scalability_data[k]["routing_efficiency"]) for k in node_keys]
    qber_means = [float(scalability_data[k]["qber"]) for k in node_keys]
    kgr_means = [float(scalability_data[k]["kgr"]) for k in node_keys]
    co_means = [float(scalability_data[k]["overhead"]) for k in node_keys]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), dpi=dpi)

    # Panel A: EF and RE
    ax = axes[0, 0]
    ax.plot(nodes, ef_means, marker="o", color="#1A56B2", linewidth=2.0, label="Entanglement Fidelity (EF)")
    ax.plot(nodes, re_means, marker="s", color="#1B9E77", linestyle="--", linewidth=2.0, label="Routing Efficiency (RE)")
    ax.set_title("Fidelity & Routing Efficiency vs. Network Size")
    ax.set_xlabel("Network Size N (Nodes)")
    ax.set_ylabel("Normalized Score")
    ax.set_xticks(nodes)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best", frameon=True)

    # Panel B: QBER
    ax = axes[0, 1]
    ax.plot(nodes, qber_means, marker="^", color="#D95F02", linewidth=2.0, label="End-to-End QBER")
    ax.set_title("QBER Scalability Across Network Sizes")
    ax.set_xlabel("Network Size N (Nodes)")
    ax.set_ylabel("QBER")
    ax.set_xticks(nodes)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best", frameon=True)

    # Panel C: KGR
    ax = axes[1, 0]
    ax.plot(nodes, kgr_means, marker="D", color="#2B7BBA", linewidth=2.0, label="Shor-Preskill KGR")
    ax.set_title("Key Generation Rate (KGR) vs. Network Size")
    ax.set_xlabel("Network Size N (Nodes)")
    ax.set_ylabel("KGR [bits/round]")
    ax.set_xticks(nodes)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best", frameon=True)

    # Panel D: CO
    ax = axes[1, 1]
    ax.plot(nodes, co_means, marker="v", color="#7570B3", linewidth=2.0, label="Communication Overhead (CO)")
    ax.set_title("Protocol Communication Overhead vs. Network Size")
    ax.set_xlabel("Network Size N (Nodes)")
    ax.set_ylabel("Communication Overhead (CO)")
    ax.set_xticks(nodes)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout(pad=1.6)
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_ablation_and_sweep_figure(
    ablation_data: Dict[str, Dict[str, float]],
    sweeps_data: Optional[Dict[str, Any]],
    output_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """Renders component ablation impact alongside Beer-Lambert physical distance sweep."""
    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=dpi)

    # Left panel: Component Ablation
    ax0 = axes[0]
    labels = list(ablation_data.keys())
    short_labels = [
        lbl.replace("Without Federated Optimization", "No FedAvg")
           .replace("Without Topology-Aware Routing", "No TAER")
           .replace("Without Adaptive Stabilization", "No Stab.")
           .replace("Full FVQO-TAER", "Full FVQO-TAER")
        for lbl in labels
    ]
    ef_vals = [float(ablation_data[k]["EF"]) for k in labels]
    qber_vals = [float(ablation_data[k]["QBER"]) for k in labels]

    x = np.arange(len(labels))
    w = 0.36
    bars1 = ax0.bar(x - w / 2, ef_vals, width=w, color="#1A56B2", label="Entanglement Fidelity")
    bars2 = ax0.bar(x + w / 2, qber_vals, width=w, color="#D95F02", label="End-to-End QBER")

    ax0.set_title("Component Ablation Study (Multi-Seed Mean)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_labels, rotation=15, ha="right")
    ax0.set_ylabel("Metric Value")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.6)
    ax0.legend(loc="best", frameon=True)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax0.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h),
                     ha="center", va="bottom", fontsize=8.0, xytext=(0, 2), textcoords="offset points")

    # Right panel: Beer-Lambert Fiber Distance Sweep
    ax1 = axes[1]
    if sweeps_data and "distance_sweep" in sweeps_data:
        ds = sweeps_data["distance_sweep"]
        dists = ds["distance_km"]
        fids = ds["fidelity"]
        qbers = ds["qber"]
        trans = ds["transmittance"]

        ax1.plot(dists, fids, marker="o", color="#1A56B2", linewidth=2.0, label="Uhlmann Fidelity")
        ax1.plot(dists, trans, marker="^", color="#1B9E77", linestyle="--", linewidth=1.8, label="Beer-Lambert T(d)")
        ax1.plot(dists, qbers, marker="s", color="#D95F02", linestyle=":", linewidth=2.0, label="Link QBER")
        ax1.set_title("Beer-Lambert Fiber Distance & Noise Monotonicity")
        ax1.set_xlabel("Link Fiber Distance d [km]")
        ax1.set_ylabel("Physical Metric Value")
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.legend(loc="best", frameon=True)
    else:
        ax1.text(0.5, 0.5, "Distance sweep data unavailable", ha="center", va="center")

    fig.tight_layout(pad=1.5)
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_all_figures(
    summary_path: Union[str, Path] = "results/experiment_summary.json",
    output_dir: Union[str, Path] = "figures",
    dpi: int = 300,
    include_extras: bool = True,
) -> Dict[str, Path]:
    """
    Ingests results/experiment_summary.json and dynamically generates all figures.
    """
    summary = load_experiment_data(summary_path)
    trajectories = summary["trajectories"]
    iterations = trajectories["iterations"]

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    generated_figures: Dict[str, Path] = {}

    print(f"\n{'='*75}")
    print(f"Generating Publication Figures (DPI = {dpi}) dynamically from disk:")
    print(f"  Source: {Path(summary_path).resolve()}")
    print(f"  Target: {out_dir}")
    print(f"  Checkpoint Iterations ({len(iterations)}): {iterations}")
    print(f"{'='*75}")

    for metric_key, cfg in METRIC_CONFIGS.items():
        if metric_key not in trajectories:
            raise KeyError(
                f"Metric '{metric_key}' missing from 'trajectories'. Available: {list(trajectories.keys())}"
            )
        target_file = out_dir / cfg["filename"]
        saved_path = plot_single_metric_trajectory(
            iterations=iterations,
            metric_data=trajectories[metric_key],
            metric_key=metric_key,
            output_path=target_file,
            dpi=dpi,
        )
        file_size_kb = saved_path.stat().st_size / 1024.0
        generated_figures[cfg["filename"]] = saved_path
        print(f" [OK] Saved {cfg['filename']:<38} ({file_size_kb:6.1f} KB)")

    if include_extras and "scalability" in summary:
        fname = EXTRA_FIGURE_FILENAMES["SCALABILITY"]
        saved = plot_scalability_figure(summary["scalability"], out_dir / fname, dpi=dpi)
        generated_figures[fname] = saved
        print(f" [OK] Saved {fname:<38} ({saved.stat().st_size / 1024.0:6.1f} KB)")

    if include_extras and "ablation" in summary:
        fname = EXTRA_FIGURE_FILENAMES["ABLATION_SWEEP"]
        saved = plot_ablation_and_sweep_figure(
            summary["ablation"], summary.get("sweeps"), out_dir / fname, dpi=dpi
        )
        generated_figures[fname] = saved
        print(f" [OK] Saved {fname:<38} ({saved.stat().st_size / 1024.0:6.1f} KB)")

    print(f"{'='*75}")
    print(f"Generated {len(generated_figures)} organic figures with zero hardcoded arrays.\n")
    return generated_figures


def plot_qber_trajectory(summary_path="results/experiment_summary.json", output_dir="figures", dpi=300) -> Path:
    data = load_experiment_data(summary_path)["trajectories"]
    return plot_single_metric_trajectory(
        data["iterations"], data["QBER"], "QBER", Path(output_dir) / METRIC_CONFIGS["QBER"]["filename"], dpi=dpi
    )


def plot_kgr_trajectory(summary_path="results/experiment_summary.json", output_dir="figures", dpi=300) -> Path:
    data = load_experiment_data(summary_path)["trajectories"]
    return plot_single_metric_trajectory(
        data["iterations"], data["KGR"], "KGR", Path(output_dir) / METRIC_CONFIGS["KGR"]["filename"], dpi=dpi
    )


def plot_ef_trajectory(summary_path="results/experiment_summary.json", output_dir="figures", dpi=300) -> Path:
    data = load_experiment_data(summary_path)["trajectories"]
    return plot_single_metric_trajectory(
        data["iterations"], data["EF"], "EF", Path(output_dir) / METRIC_CONFIGS["EF"]["filename"], dpi=dpi
    )


def plot_re_trajectory(summary_path="results/experiment_summary.json", output_dir="figures", dpi=300) -> Path:
    data = load_experiment_data(summary_path)["trajectories"]
    return plot_single_metric_trajectory(
        data["iterations"], data["RE"], "RE", Path(output_dir) / METRIC_CONFIGS["RE"]["filename"], dpi=dpi
    )


def plot_co_trajectory(summary_path="results/experiment_summary.json", output_dir="figures", dpi=300) -> Path:
    data = load_experiment_data(summary_path)["trajectories"]
    return plot_single_metric_trajectory(
        data["iterations"], data["CO"], "CO", Path(output_dir) / METRIC_CONFIGS["CO"]["filename"], dpi=dpi
    )
