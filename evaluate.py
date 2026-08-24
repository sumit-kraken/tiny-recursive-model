"""
Comprehensive Evaluation & Benchmarking Script
Compares TRM vs Baseline LLM on Parameter Efficiency, Exact Match Accuracy, and Inference Speed.
"""

import os
from typing import Dict, Any

import matplotlib.pyplot as plt


def format_benchmark_table(trm_metrics: Dict[str, Any], llm_metrics: Dict[str, Any], puzzle_name: str) -> str:
    trm_params = trm_metrics["num_params"]
    llm_name = llm_metrics.get("model_name", "Baseline LLM")
    llm_params = llm_metrics.get("num_params", None)
    
    if llm_params is not None and isinstance(llm_params, (int, float)):
        param_str = f"{llm_params:,}"
        ratio_str = f"**{llm_params / max(trm_params, 1):.2f}x smaller**"
    else:
        param_str = "Cloud Frontier LLM (Gemini API)"
        ratio_str = "**Sub-1M local model vs Cloud API**"

    table_md = f"""
### Benchmark Results: {puzzle_name} Puzzle

| Metric | Tiny Recursive Model (TRM) | {llm_name} | Ratio / Advantage |
| :--- | :--- | :--- | :--- |
| **Model Parameters** | **{trm_params:,}** | {param_str} | {ratio_str} |
| **Exact Match Accuracy** | **{trm_metrics['accuracy']*100:.2f}%** | {llm_metrics['accuracy']*100:.2f}% | **+{(trm_metrics['accuracy'] - llm_metrics['accuracy'])*100:.2f}% improvement** |
| **Average Supervision Steps** | {trm_metrics.get('avg_supervision_steps', 1.0):.2f} | 1.00 (Single Response) | Recursive Depth ($T={trm_metrics.get('t_recursions', 3)}$, $n={trm_metrics.get('n_latent_steps', 6)}$) |
| **Inference Speed** | {trm_metrics['samples_per_sec']:.1f} samples/sec | {llm_metrics['samples_per_sec']:.2f} samples/sec | {trm_metrics['samples_per_sec'] / max(llm_metrics['samples_per_sec'], 1e-5):.2f}x relative throughput |
| **Execution Architecture** | **Local 2-Layer Neural Network** | {llm_name} | **Local Zero-Latency Inference** |
"""
    return table_md


def plot_benchmark_comparison(trm_metrics: Dict[str, Any], llm_metrics: Dict[str, Any], puzzle_name: str, save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    llm_name = llm_metrics.get("model_name", "Baseline LLM")
    fig.suptitle(f"TRM vs {llm_name} Benchmark - {puzzle_name}", fontsize=14, fontweight="bold")

    models = ["TRM (Ours)", llm_name]
    colors = ["#3498db", "#e74c3c"]

    # Plot 1: Parameter Count or Relative Latency Comparison
    if "num_params" in llm_metrics and isinstance(llm_metrics["num_params"], (int, float)):
        params = [trm_metrics["num_params"] / 1e6, llm_metrics["num_params"] / 1e6]
        bars1 = axes[0].bar(models, params, color=colors, width=0.5)
        axes[0].set_ylabel("Parameters (Millions)", fontsize=12)
        axes[0].set_title("Parameter Efficiency (Lower is Better)", fontsize=12)
        for bar in bars1:
            yval = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, yval + 0.05, f"{yval:.2f}M", ha="center", va="bottom", fontweight="bold")
    else:
        throughput = [trm_metrics["samples_per_sec"], llm_metrics["samples_per_sec"]]
        bars1 = axes[0].bar(models, throughput, color=colors, width=0.5)
        axes[0].set_ylabel("Samples / Second", fontsize=12)
        axes[0].set_title("Inference Speed (Higher is Better)", fontsize=12)
        for bar in bars1:
            yval = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, yval + 0.1, f"{yval:.1f}/s", ha="center", va="bottom", fontweight="bold")

    # Plot 2: Exact Match Accuracy Comparison
    accuracies = [trm_metrics["accuracy"] * 100, llm_metrics["accuracy"] * 100]
    bars2 = axes[1].bar(models, accuracies, color=colors, width=0.5)
    axes[1].set_ylabel("Exact Match Accuracy (%)", fontsize=12)
    axes[1].set_title("Puzzle Accuracy (Higher is Better)", fontsize=12)
    axes[1].set_ylim(0, 105)
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.1f}%", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Benchmark comparison chart saved to: {save_path}")

