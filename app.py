import streamlit as st
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_data
from src.model import PCAVisualizer

st.set_page_config(page_title="PCA Visualizer", page_icon="📊", layout="wide")
st.title("📊 PCA Visualizer")
st.markdown("Principal Component Analysis — dimensionality reduction and feature loadings.")

dataset_name = st.selectbox("Dataset", ["wine", "iris", "breast_cancer", "digits"])
X, y, fn = load_data(dataset_name)

tab1, tab2, tab3 = st.tabs(["2D Projection", "Variance", "Loadings"])

with tab1:
    n_comp = st.slider("Components", 2, min(10, X.shape[1]), 2)
    if st.button("Run PCA", type="primary"):
        pca = PCAVisualizer(n_components=n_comp)
        X_trans = pca.fit_transform(X, fn)
        df_plot = pd.DataFrame(X_trans[:, :2], columns=["PC1", "PC2"])
        df_plot["Class"] = y.astype(str)
        st.scatter_chart(df_plot, x="PC1", y="PC2", color="Class", size=40)
        st.caption(f"Explained: PC1={pca.explained_variance_ratio_[0]:.1%}, PC2={pca.explained_variance_ratio_[1]:.1%}")

with tab2:
    if st.button("Analyze Variance", type="primary"):
        pca = PCAVisualizer()
        pca.fit(X, fn)
        opt = pca.find_optimal_components(X)
        st.metric("Optimal Components (95%)", opt["optimal_components"])
        df_var = pd.DataFrame({
            "PC": [f"PC{i+1}" for i in range(len(opt["explained_variance_ratio"]))],
            "Individual": opt["explained_variance_ratio"],
            "Cumulative": opt["cumulative_variance"],
        })
        st.bar_chart(df_var.set_index("PC")["Individual"])
        st.line_chart(df_var.set_index("PC")["Cumulative"])

with tab3:
    if st.button("Show Loadings", type="primary"):
        pca = PCAVisualizer(n_components=min(5, X.shape[1]))
        pca.fit(X, fn)
        loadings = pca.get_loadings()
        df_load = pd.DataFrame(loadings, index=fn)
        st.dataframe(df_load.style.background_gradient(cmap="RdBu", axis=None), use_container_width=True)
