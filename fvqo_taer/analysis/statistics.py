"""
Statistical validation, hypothesis testing, and report table generation module:
- Exact Student's t 95% Confidence Intervals: mean +/- t_{0.975, n-1} * SE
- One-way ANOVA (F-statistic, df_between, df_within, p-value, eta^2)
- Tukey's Honestly Significant Difference (HSD) post-hoc pairwise comparisons
- Paired Student's t-test (ttest_rel) across identical Monte Carlo topologies/seeds
- Automated Markdown & LaTeX tables matching experimental datasets
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Any
from dataclasses import dataclass


@dataclass
class MetricSummary:
    method_name: str
    mean: float
    std: float
    ci_lower: float
    ci_upper: float
    best_case: float
    n_samples: int


@dataclass
class ANOVAResult:
    metric_name: str
    f_statistic: float
    p_value: float
    df_between: int
    df_within: int
    eta_squared: float
    is_significant: bool  # p < 0.01


@dataclass
class PairedTTestResult:
    metric_name: str
    baseline_name: str
    proposed_name: str
    t_statistic: float
    p_value: float
    mean_diff: float
    cohens_dz: float
    df: int
    is_significant: bool  # p < 0.01


def compute_metric_summary(
    data: np.ndarray,
    method_name: str,
    higher_is_better: bool = True,
) -> MetricSummary:
    """
    Computes mean, sample std, exact Student's t 95% CI, and best-case statistic.
    """
    arr = np.asarray(data, dtype=float)
    n = len(arr)
    mean_val = float(np.mean(arr)) if n > 0 else 0.0
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std_val / np.sqrt(n) if n > 0 else 0.0

    if n > 1:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
    else:
        t_crit = 1.96

    ci_lower = float(mean_val - t_crit * se)
    ci_upper = float(mean_val + t_crit * se)
    best_val = (float(np.max(arr)) if higher_is_better else float(np.min(arr))) if n > 0 else 0.0

    return MetricSummary(
        method_name=method_name,
        mean=mean_val,
        std=std_val,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        best_case=best_val,
        n_samples=n,
    )


def compute_anova_analysis(data_dict: Dict[str, np.ndarray], metric_name: str) -> ANOVAResult:
    """Performs one-way ANOVA across evaluated methods and computes eta^2 effect size."""
    groups = [np.asarray(g, dtype=float) for g in data_dict.values()]
    k = len(groups)
    n_total = sum(len(g) for g in groups)

    f_stat, p_val = stats.f_oneway(*groups)

    grand_mean = float(np.mean(np.concatenate(groups)))
    ss_between = sum(len(g) * ((float(np.mean(g)) - grand_mean) ** 2) for g in groups)
    ss_within = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in groups)
    ss_total = ss_between + ss_within
    eta_sq = float(ss_between / ss_total) if ss_total > 0.0 else 0.0

    df_between = k - 1
    df_within = n_total - k

    return ANOVAResult(
        metric_name=metric_name,
        f_statistic=float(f_stat),
        p_value=float(p_val),
        df_between=df_between,
        df_within=df_within,
        eta_squared=eta_sq,
        is_significant=bool(p_val < 0.01),
    )


def compute_paired_ttest(
    proposed_data: np.ndarray,
    baseline_data: np.ndarray,
    metric_name: str,
    baseline_name: str,
    proposed_name: str = "Proposed FVQO-TAER",
) -> PairedTTestResult:
    """
    Performs two-sided paired Student's t-test (scipy.stats.ttest_rel) across
    identical Monte Carlo network topologies/seeds.
    """
    a = np.asarray(proposed_data, dtype=float)
    b = np.asarray(baseline_data, dtype=float)
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohens_dz = float(mean_diff / std_diff) if std_diff > 1e-12 else 0.0

    if std_diff <= 1e-15:
        t_stat = 0.0
        p_val = 1.0
    else:
        t_stat, p_val = stats.ttest_rel(a, b)

    return PairedTTestResult(
        metric_name=metric_name,
        baseline_name=baseline_name,
        proposed_name=proposed_name,
        t_statistic=float(t_stat),
        p_value=float(p_val),
        mean_diff=mean_diff,
        cohens_dz=cohens_dz,
        df=max(0, len(diff) - 1),
        is_significant=bool(p_val < 0.01),
    )


def compute_tukey_hsd(data_dict: Dict[str, np.ndarray]) -> Any:
    """Executes Tukey HSD post-hoc pairwise test."""
    groups = [data_dict[k] for k in data_dict.keys()]
    try:
        return stats.tukey_hsd(*groups)
    except Exception as e:
        return str(e)


def generate_markdown_tables(all_summaries: Dict[str, List[MetricSummary]]) -> str:
    """Generates clean Markdown statistical summary tables."""
    md = []
    titles = {
        "QBER": "Table 4: Statistical Summary of Quantum Bit Error Rate (QBER)",
        "KGR": "Table 5: Statistical Summary of Key Generation Rate (KGR, bits/round)",
        "EF": "Table 6: Statistical Summary of Entanglement Fidelity (EF)",
        "RE": "Table 7: Statistical Summary of Routing Efficiency (RE)",
        "CO": "Table 8: Statistical Summary of Communication Overhead (CO)",
        "Latency_ms": "Table 8b: Computational Control Latency (ms/session)",
    }

    for metric_key, summaries in all_summaries.items():
        title = titles.get(metric_key, f"Statistical Summary of {metric_key}")
        md.append(f"### {title}\n")
        md.append("| Method | Mean | Std. Dev. | 95% CI | Best-Case |")
        md.append("| :--- | :--- | :--- | :--- | :--- |")
        for s in summaries:
            fmt = ".2f" if metric_key in ("KGR", "Latency_ms") else ".4f"
            md.append(
                f"| {s.method_name} | {s.mean:{fmt}} | {s.std:{fmt}} | "
                f"[{s.ci_lower:{fmt}}, {s.ci_upper:{fmt}}] | {s.best_case:{fmt}} |"
            )
        md.append("")

    return "\n".join(md)


def generate_latex_tables(
    all_summaries: Dict[str, List[MetricSummary]],
    anova_results: Dict[str, ANOVAResult],
    paired_results: List[PairedTTestResult],
) -> str:
    """Generates IEEE/SCI LaTeX tables directly from experimental statistics."""
    lines = [
        "% Auto-generated LaTeX statistical benchmark tables from organic FVQO-TAER outputs",
        "",
    ]
    for metric_key, summaries in all_summaries.items():
        safe_metric_tex = metric_key.replace("_", "\\_")
        lines.append(f"\\begin{{table}}[ht]")
        lines.append("\\centering")
        lines.append(f"\\caption{{Statistical Summary of {safe_metric_tex}}}")
        lines.append("\\begin{tabular}{lcccc}")
        lines.append("\\hline")
        lines.append("Method & Mean & Std. Dev. & 95\\% CI & Best-Case \\\\")
        lines.append("\\hline")
        fmt = ".2f" if metric_key in ("KGR", "Latency_ms") else ".4f"
        for s in summaries:
            lines.append(
                f"{s.method_name} & {s.mean:{fmt}} & {s.std:{fmt}} & "
                f"[{s.ci_lower:{fmt}}, {s.ci_upper:{fmt}}] & {s.best_case:{fmt}} \\\\"
            )
        lines.append("\\hline")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}\n")

    lines.append("\\begin{table}[ht]")
    lines.append("\\centering")
    lines.append("\\caption{One-Way ANOVA Results Across Evaluated Methods}")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\hline")
    lines.append("Metric & $F$-Statistic & $df$ & $p$-Value & $\\eta^2$ \\\\")
    lines.append("\\hline")
    for mk, av in anova_results.items():
        lines.append(
            f"{mk} & {av.f_statistic:.2f} & ({av.df_between}, {av.df_within}) & "
            f"{av.p_value:.3e} & {av.eta_squared:.4f} \\\\"
        )
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}\n")

    if paired_results:
        lines.append("\\begin{table}[ht]")
        lines.append("\\centering")
        lines.append("\\caption{Paired Student's t-Test: Proposed FVQO-TAER vs. Baselines}")
        lines.append("\\begin{tabular}{llcccc}")
        lines.append("\\hline")
        lines.append("Metric & Baseline & Mean Diff & $t$-Stat & $p$-Value & Cohen's $d_z$ \\\\")
        lines.append("\\hline")
        for pr in paired_results:
            lines.append(
                f"{pr.metric_name} & {pr.baseline_name} & {pr.mean_diff:.4f} & "
                f"{pr.t_statistic:.2f} & {pr.p_value:.3e} & {pr.cohens_dz:.3f} \\\\"
            )
        lines.append("\\hline")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}\n")

    return "\n".join(lines)
