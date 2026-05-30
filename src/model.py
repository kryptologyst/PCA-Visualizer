import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from loguru import logger
from typing import Optional


class PCAVisualizer:
    def __init__(self, n_components: int = 2, random_state: int = 42):
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.components_ = None
        self.explained_variance_ratio_ = None
        self.feature_names_: list = []

    def fit(self, X: np.ndarray, feature_names: list = None) -> "PCAVisualizer":
        self.feature_names_ = feature_names or [f"f{i}" for i in range(X.shape[1])]
        X_scaled = self.scaler.fit_transform(X)
        self.pca.fit(X_scaled)
        self.components_ = self.pca.components_
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        logger.info(
            f"PCA fitted: {self.n_components} components, "
            f"explained variance: {self.explained_variance_ratio_.sum():.2%}"
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)

    def fit_transform(self, X: np.ndarray, feature_names: list = None) -> np.ndarray:
        self.fit(X, feature_names)
        return self.transform(X)

    def get_loadings(self) -> dict:
        loadings = {}
        for i in range(self.n_components):
            loadings[f"PC{i+1}"] = dict(
                zip(self.feature_names_, self.components_[i])
            )
        return loadings

    def find_optimal_components(self, X: np.ndarray, threshold: float = 0.95) -> dict:
        X_scaled = self.scaler.fit_transform(X)
        pca_full = PCA().fit(X_scaled)
        cumsum = np.cumsum(pca_full.explained_variance_ratio_)
        optimal = int(np.argmax(cumsum >= threshold) + 1)
        return {
            "n_components_total": len(pca_full.explained_variance_ratio_),
            "explained_variance_ratio": pca_full.explained_variance_ratio_.tolist(),
            "cumulative_variance": cumsum.tolist(),
            "optimal_components": optimal,
            "threshold": threshold,
        }
