# PCA Visualizer

**Principal Component Analysis** for dimensionality reduction with interactive visualizations.

## Overview

- Four datasets: Wine, Iris, Breast Cancer, Digits
- 2D/3D projection with class coloring
- Explained variance analysis with optimal component detection
- Feature loadings heatmap
- **Streamlit dashboard** with interactive exploration

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
# CLI: python -m src.main analyze --dataset wine
pytest tests/ -v
```

## Docker

```bash
docker compose up --build
```

## License

MIT
# PCA-Visualizer
