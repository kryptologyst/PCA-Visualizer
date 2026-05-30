import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional
from loguru import logger


class PCAVis:
    @staticmethod
    def plot_2d_projection(X_2d, y, class_names=None, save_path=None):
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="viridis", edgecolor="k", s=50, alpha=0.8)
        if class_names:
            plt.colorbar(scatter, ticks=range(len(class_names)), label="Class")
        plt.xlabel("PC1"); plt.ylabel("PC2")
        plt.title("PCA 2D Projection")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    @staticmethod
    def plot_explained_variance(evr, cumsum, optimal, save_path=None):
        fig, ax1 = plt.subplots(figsize=(10, 5))
        x = range(1, len(evr) + 1)
        ax1.bar(x, evr, alpha=0.7, color="steelblue", label="Individual")
        ax1.set_xlabel("Principal Component"); ax1.set_ylabel("Explained Variance Ratio")
        ax2 = ax1.twinx()
        ax2.plot(x, cumsum, "ro-", linewidth=2, label="Cumulative")
        ax2.set_ylabel("Cumulative Variance")
        ax2.axhline(0.95, color="green", linestyle="--", label="95% threshold")
        ax2.axvline(optimal, color="red", linestyle="--", label=f"Optimal={optimal}")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2)
        plt.title("Explained Variance by Component")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    @staticmethod
    def plot_loadings_heatmap(loadings, save_path=None):
        pcs = list(loadings.keys())
        features = list(loadings[pcs[0]].keys())
        matrix = np.array([[loadings[pc][f] for f in features] for pc in pcs])
        plt.figure(figsize=(max(8, len(features) * 1.2), len(pcs) * 1.5))
        sns.heatmap(matrix, xticklabels=features, yticklabels=pcs, cmap="RdBu_r", center=0, annot=True, fmt=".2f")
        plt.title("PCA Loadings")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
