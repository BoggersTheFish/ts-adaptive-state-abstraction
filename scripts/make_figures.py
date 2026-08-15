#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tsasa-matplotlib")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.alpha": 0.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def correction_figure() -> None:
    result = json.loads((ROOT / "artifacts/sealed-correction/result.json").read_text())
    methods = result["policy_matrix"]["methods"]
    labels = ["Current\nobservation", "TS certified\n1-bit memory", "Oracle public\nmemory", "GRU"]
    colors = ["#8A94A6", "#1976D2", "#4CAF7A", "#A66DD4"]
    means = [100 * row["aggregate"]["mean_success_rate"] for row in methods]
    values = [
        [100 * run["evaluation"]["success_rate"] for run in row["runs"]]
        for row in methods
    ]
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(7.2, 4.3), constrained_layout=True)
    ax.bar(x, means, color=colors, width=0.68, alpha=0.88, zorder=2)
    offsets = np.linspace(-0.22, 0.22, len(values[0]))
    for index, observations in enumerate(values):
        ax.scatter(
            np.full(len(observations), x[index]) + offsets,
            observations,
            s=18,
            color="#1F2933",
            alpha=0.55,
            linewidths=0,
            zorder=3,
        )
    for index, value in enumerate(means):
        ax.text(index, min(104, value + 2.2), f"{value:.1f}%", ha="center", weight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylabel("T-Maze success (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Confirmatory correction: 20 untouched seeds")
    ax.text(
        0.01,
        -0.22,
        "Dots are individual training seeds; bars are seed means. All policies receive 1M environment steps.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#4B5563",
    )
    fig.savefig(FIGURES / "tmaze-correction-success.png", dpi=220)
    fig.savefig(FIGURES / "tmaze-correction-success.pdf")
    plt.close(fig)


def audit_trail_figure() -> None:
    parent = json.loads((ROOT / "artifacts/sealed/result.json").read_text())
    correction = json.loads((ROOT / "artifacts/sealed-correction/result.json").read_text())
    parent_values = [
        100 * run["evaluation"]["success_rate"]
        for run in next(
            row
            for row in parent["tmaze_policy_matrix"]["methods"]
            if row["method"] == "ts-certified-persistent-cue-ppo"
        )["runs"]
    ]
    correction_values = [
        100 * run["evaluation"]["success_rate"]
        for run in next(
            row
            for row in correction["policy_matrix"]["methods"]
            if row["method"] == "ts-certified-persistent-cue-ppo"
        )["runs"]
    ]
    groups = [parent_values, correction_values]
    labels = ["Sealed v0.1\nfailed gate", "Confirmatory v0.2\npassed gate"]
    colors = ["#D97706", "#1976D2"]
    fig, ax = plt.subplots(figsize=(5.8, 4.2), constrained_layout=True)
    for index, observations in enumerate(groups):
        offsets = np.linspace(-0.18, 0.18, len(observations))
        ax.scatter(
            np.full(len(observations), index) + offsets,
            observations,
            s=30,
            color=colors[index],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.4,
        )
        ax.hlines(np.mean(observations), index - 0.26, index + 0.26, color="#111827", linewidth=2.2)
        ax.text(index, min(105, np.mean(observations) + 3), f"mean {np.mean(observations):.1f}%", ha="center", weight="bold")
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 108)
    ax.set_xticks([0, 1], labels)
    ax.set_ylabel("TS T-Maze success (%)")
    ax.set_title("The failed parent result remains visible")
    ax.text(
        0.01,
        -0.22,
        "v0.2 changes only the declared PPO optimizer setting and uses 20 new seeds.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#4B5563",
    )
    fig.savefig(FIGURES / "sealed-parent-and-correction.png", dpi=220)
    fig.savefig(FIGURES / "sealed-parent-and-correction.pdf")
    plt.close(fig)


def rocksample_figure() -> None:
    result = json.loads((ROOT / "artifacts/sealed/result.json").read_text())
    methods = result["rocksample_policy_matrix"]["methods"]
    labels = ["Current", "TS last\nobservation", "Bayes\nlog-odds", "Oracle", "GRU"]
    means = [row["aggregate"]["mean_return"] for row in methods]
    values = [[run["evaluation"]["mean_return"] for run in row["runs"]] for row in methods]
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.27)
    ax.bar(x, means, width=0.68, color=["#8A94A6", "#1976D2", "#3F8EFC", "#4CAF7A", "#A66DD4"], alpha=0.88)
    for index, observations in enumerate(values):
        ax.scatter(
            np.full(len(observations), index) + np.linspace(-0.13, 0.13, len(observations)),
            observations,
            color="#1F2933",
            s=25,
            alpha=0.65,
            zorder=3,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Undiscounted episode return")
    ax.set_title("RockSample 5x5 feasibility stress test (3 seeds)")
    ax.text(
        0.01,
        -0.22,
        "Secondary, high-variance result. The verifier selected last-observation memory;\n"
        "Bayes filtering was more stable across these three seeds.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#4B5563",
    )
    fig.savefig(FIGURES / "rocksample-feasibility.png", dpi=220)
    fig.savefig(FIGURES / "rocksample-feasibility.pdf")
    plt.close(fig)


def main() -> None:
    _style()
    correction_figure()
    audit_trail_figure()
    rocksample_figure()
    for path in sorted(FIGURES.iterdir()):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
