import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import PCAVisualizer
from src.data import load_data


class TestPCAVisualizer:
    @pytest.fixture
    def data(self):
        return load_data("wine")

    @pytest.fixture
    def fitted(self, data):
        X, _, fn = data
        pca = PCAVisualizer(n_components=2)
        pca.fit(X, fn)
        return pca

    def test_fit(self, fitted):
        assert fitted.explained_variance_ratio_ is not None
        assert len(fitted.explained_variance_ratio_) == 2

    def test_transform_shape(self, fitted, data):
        X, _, _ = data
        X_2d = fitted.transform(X)
        assert X_2d.shape == (len(X), 2)

    def test_explained_variance_range(self, fitted):
        assert 0 <= sum(fitted.explained_variance_ratio_) <= 1

    def test_loadings(self, fitted):
        loadings = fitted.get_loadings()
        assert "PC1" in loadings
        assert len(loadings["PC1"]) > 0

    def test_optimal_components(self, data):
        X, _, _ = data
        pca = PCAVisualizer()
        opt = pca.find_optimal_components(X)
        assert 1 <= opt["optimal_components"] <= X.shape[1]
        assert opt["cumulative_variance"][-1] == pytest.approx(1.0, abs=0.01)
