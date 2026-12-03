"""Shared plotting utilities for reliability/dimensionality
figures. Keep style minimal and consistent; always save numeric source
data alongside each figure (as .npz or .tsv in the same results
subdirectory) so figures are reproducible without re-running analyses.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def savefig(fig, path: Path, dpi: int = 150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_identification_matrix(
    R: np.ndarray,
    conditions: list[str],
    out_path: Path,
    title: str = "Test<->Training identification matrix",
):
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-np.abs(R).max(), vmax=np.abs(R).max())
    ax.set_xlabel("Training task")
    ax.set_ylabel("Test task")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Pearson r", shrink=0.8)
    savefig(fig, out_path)


def plot_r_distribution(
    values: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    title: str,
    xlabel: str = "r (test <-> training)",
):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=30, color="steelblue", edgecolor="white")
    ax.axvline(np.median(values), color="darkred", lw=2, label=f"median={np.median(values):.3f}")
    ax.axvline(0, color="gray", lw=1, ls="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend()
    savefig(fig, out_path)


def plot_spectrum(eigenvalues: np.ndarray, out_path: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(np.arange(1, len(eigenvalues) + 1), eigenvalues, "o-", ms=3)
    axes[0].set_xlabel("component")
    axes[0].set_ylabel("eigenvalue")
    axes[0].set_yscale("log")
    axes[0].set_title("Singular spectrum (log scale)")

    cum = np.cumsum(eigenvalues) / eigenvalues.sum()
    axes[1].plot(np.arange(1, len(cum) + 1), cum, "o-", ms=3, color="darkgreen")
    for frac in [0.5, 0.8, 0.9]:
        axes[1].axhline(frac, color="gray", ls=":", lw=0.8)
    axes[1].set_xlabel("component")
    axes[1].set_ylabel("cumulative variance fraction")
    axes[1].set_title("Cumulative explained variance")
    fig.suptitle(title)
    savefig(fig, out_path)


def plot_growth_curve(
    n_grid: np.ndarray, curves: dict[str, np.ndarray], out_path: Path, title: str, ylabel: str
):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for label, y in curves.items():
        ax.plot(n_grid, y, "o-", ms=3, label=label)
    ax.set_xlabel("number of tasks (n)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    savefig(fig, out_path)


def plot_stability_curve(
    ranks: np.ndarray,
    overlap: np.ndarray,
    null_mean: np.ndarray,
    null_upper: np.ndarray,
    out_path: Path,
    title: str,
):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(ranks, overlap, "o-", color="darkblue", label="observed subspace overlap")
    ax.plot(ranks, null_mean, "--", color="gray", label="null mean (random subspaces)")
    ax.fill_between(ranks, null_mean, null_upper, color="gray", alpha=0.3, label="null 95th pct")
    ax.set_xlabel("candidate core rank r")
    ax.set_ylabel("projector overlap tr(P_A P_B)/r")
    ax.set_title(title)
    ax.legend(fontsize=8)
    savefig(fig, out_path)
