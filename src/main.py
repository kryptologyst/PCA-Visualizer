import typer
import sys
from loguru import logger

from .config import settings
from .data import load_data
from .model import PCAVisualizer
from .visualizer import PCAVis

app = typer.Typer(help="PCA Visualizer CLI")
logger.remove()
logger.add(sys.stderr, level=settings.log_level)


@app.command()
def analyze(
    dataset: str = typer.Option("wine", help="Dataset: iris, wine, breast_cancer, digits"),
    n_components: int = typer.Option(2, help="Number of components"),
    visualize: bool = typer.Option(True, help="Generate plots"),
):
    logger.info(f"Running PCA on {dataset}...")
    X, y, fn = load_data(dataset)
    pca = PCAVisualizer(n_components=n_components)
    X_2d = pca.fit_transform(X, fn)
    logger.info(f"Explained variance: {pca.explained_variance_ratio_}")
    logger.info(f"Loadings: {pca.get_loadings()}")
    optimal = pca.find_optimal_components(X)
    logger.info(f"Optimal components (95%): {optimal['optimal_components']}")
    if visualize:
        vis = PCAVis()
        vis.plot_2d_projection(X_2d, y, save_path=settings.plots_dir / "pca_2d.png")
        vis.plot_explained_variance(
            optimal["explained_variance_ratio"], optimal["cumulative_variance"],
            optimal["optimal_components"],
            save_path=settings.plots_dir / "explained_variance.png",
        )
        vis.plot_loadings_heatmap(pca.get_loadings(), save_path=settings.plots_dir / "loadings.png")
    logger.success("Analysis complete!")


if __name__ == "__main__":
    app()
