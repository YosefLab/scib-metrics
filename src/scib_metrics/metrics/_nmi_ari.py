import logging
import random
import warnings
from collections.abc import Callable

import igraph
import numpy as np
from scipy.sparse import spmatrix
from sklearn.metrics.cluster import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    contingency_matrix,
    normalized_mutual_info_score,
)
from sklearn.utils import check_array, check_consistent_length

from scib_metrics.nearest_neighbors import NeighborsResults
from scib_metrics.utils import KMeans

logger = logging.getLogger(__name__)


def _compute_clustering_kmeans(X: np.ndarray, n_clusters: int) -> np.ndarray:
    kmeans = KMeans(n_clusters)
    kmeans.fit(X)
    return kmeans.labels_


def _compute_clustering_leiden(connectivity_graph: spmatrix, resolution: float, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    igraph.set_random_number_generator(rng)
    # The connectivity graph with the umap method is symmetric, but we need to first make it directed
    # to have both sets of edges as is done in scanpy. See test for more details.
    g = igraph.Graph.Weighted_Adjacency(connectivity_graph, mode="directed")
    g.to_undirected(mode="each")
    clustering = g.community_leiden(objective_function="modularity", weights="weight", resolution=resolution)
    clusters = clustering.membership
    return np.asarray(clusters)


def _compute_nmi_ari_cluster_labels(
    X: spmatrix,
    labels: np.ndarray,
    resolution: float = 1.0,
    seed: int = 42,
) -> tuple[float, float]:
    labels_pred = _compute_clustering_leiden(X, resolution, seed)
    nmi = normalized_mutual_info_score(labels, labels_pred, average_method="arithmetic")
    ari = adjusted_rand_score(labels, labels_pred)
    return nmi, ari


def _balance_classes(labels: np.ndarray, labels_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rescale every class to the mean class size, keeping how its cells are spread over the clusters.

    The chance correction of the AMI needs whole cells. The rescaled counts are rounded down, and the cells left over
    in each class go to the clusters with the largest remainders, so that all classes end up with the same size.
    The result is returned as one pair of labels per cell.
    """
    table = contingency_matrix(labels, labels_pred)
    # Remainders can tie, and then the first cluster gets the cell. Order the clusters by size and content, so that the
    # scores do not depend on how the clusters are numbered.
    table = table[:, np.lexsort((*table, -table.sum(axis=0)))]
    class_sizes = table.sum(axis=1, keepdims=True)
    target_size = round(class_sizes.mean())
    table, remainders = np.divmod(table * target_size, class_sizes)
    n_left_over = target_size - table.sum(axis=1, keepdims=True)
    remainder_ranks = np.argsort(np.argsort(-remainders, axis=1, kind="stable"), axis=1)
    table += remainder_ranks < n_left_over
    class_idx, cluster_idx = np.indices(table.shape)
    return np.repeat(class_idx, table.ravel()), np.repeat(cluster_idx, table.ravel())


def _balanced_ami_ari(labels: np.ndarray, labels_pred: np.ndarray) -> tuple[float, float]:
    labels = check_array(labels, ensure_2d=False, dtype=None)
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D: shape is {labels.shape}")
    check_consistent_length(labels, labels_pred)
    labels, labels_pred = _balance_classes(labels, labels_pred)
    ami = adjusted_mutual_info_score(labels, labels_pred, average_method="arithmetic")
    ari = adjusted_rand_score(labels, labels_pred)
    return ami, ari


def _compute_balanced_ami_ari_cluster_labels(
    X: spmatrix,
    labels: np.ndarray,
    resolution: float = 1.0,
    seed: int = 42,
) -> tuple[float, float]:
    labels_pred = _compute_clustering_leiden(X, resolution, seed)
    return _balanced_ami_ari(labels, labels_pred)


def _score_leiden_clusters(
    compute_fn: Callable[..., tuple[float, float]],
    X: NeighborsResults,
    labels: np.ndarray,
    optimize_resolution: bool,
    resolution: float,
    n_jobs: int,
    seed: int,
) -> tuple[float, float]:
    """Run `compute_fn`, at the resolution with the highest first score if `optimize_resolution`."""
    conn_graph = X.knn_graph_connectivities
    if not optimize_resolution:
        return compute_fn(conn_graph, labels, resolution, seed=seed)

    n = 10
    resolutions = np.array([2 * x / n for x in range(1, n + 1)])
    try:
        from joblib import Parallel, delayed

        out = Parallel(n_jobs=n_jobs)(delayed(compute_fn)(conn_graph, labels, r, seed=seed) for r in resolutions)
    except ImportError:
        warnings.warn("Using for loop over clustering resolutions. `pip install joblib` for parallelization.")
        out = [compute_fn(conn_graph, labels, r, seed=seed) for r in resolutions]
    scores = np.array(out)
    first, second = scores[np.argmax(scores[:, 0]), :]
    return first, second


def nmi_ari_cluster_labels_kmeans(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute nmi and ari between k-means clusters and labels.

    This deviates from the original implementation in scib by using k-means
    with k equal to the known number of cell types/labels. This leads to
    a more efficient computation of the nmi and ari scores.

    Parameters
    ----------
    X
        Array of shape (n_cells, n_features).
    labels
        Array of shape (n_cells,) representing label values

    Returns
    -------
    nmi
        Normalized mutual information score
    ari
        Adjusted rand index score
    """
    X = check_array(X, accept_sparse=False, ensure_2d=True)
    n_clusters = len(np.unique(labels))
    labels_pred = _compute_clustering_kmeans(X, n_clusters)
    nmi = normalized_mutual_info_score(labels, labels_pred, average_method="arithmetic")
    ari = adjusted_rand_score(labels, labels_pred)

    return {"nmi": nmi, "ari": ari}


def nmi_ari_cluster_labels_leiden(
    X: NeighborsResults,
    labels: np.ndarray,
    optimize_resolution: bool = True,
    resolution: float = 1.0,
    n_jobs: int = 1,
    seed: int = 42,
) -> dict[str, float]:
    """Compute nmi and ari between leiden clusters and labels.

    This deviates from the original implementation in scib by using leiden instead of
    louvain clustering. Installing joblib allows for parallelization of the leiden
    resoution optimization.

    Parameters
    ----------
    X
        A :class:`~scib_metrics.utils.nearest_neighbors.NeighborsResults` object.
    labels
        Array of shape (n_cells,) representing label values
    optimize_resolution
        Whether to optimize the resolution parameter of leiden clustering by searching over
        10 values
    resolution
        Resolution parameter of leiden clustering. Only used if optimize_resolution is False.
    n_jobs
        Number of jobs for parallelizing resolution optimization via joblib. If -1, all CPUs
        are used.
    seed
        Seed used for reproducibility of clustering.

    Returns
    -------
    nmi
        Normalized mutual information score
    ari
        Adjusted rand index score
    """
    nmi, ari = _score_leiden_clusters(
        _compute_nmi_ari_cluster_labels, X, labels, optimize_resolution, resolution, n_jobs, seed
    )

    return {"nmi": nmi, "ari": ari}


def balanced_ami_ari_cluster_labels_kmeans(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute class-balanced ami and ari between k-means clusters and labels :cite:p:`maan2024characterizing`.

    The plain scores weight each label by its number of cells, so losing a rare cell type hardly changes
    them. Here every label is first rescaled to the same number of cells, so that each one counts equally.
    The clustering is the same as in :func:`~scib_metrics.nmi_ari_cluster_labels_kmeans`.

    Parameters
    ----------
    X
        Array of shape (n_cells, n_features).
    labels
        Array of shape (n_cells,) representing label values

    Returns
    -------
    ami
        Balanced adjusted mutual information score
    ari
        Balanced adjusted rand index score

    Notes
    -----
    Labels with only a few cells inflate these scores. Their cells share a few clusters by chance, and the
    rescaling counts that as strong agreement. With two labels of 1000 cells and a third one of 1, 5 or 20 cells,
    8 random clusters get an average balanced ari of 0.32, 0.07 and 0.02 instead of 0. Consider removing such
    labels beforehand.

    The rescaled counts are rounded to whole cells without changing the size of a label. This is coarse when labels
    have fewer cells than there are clusters. The authors' implementation truncates the counts, which makes labels
    smaller, so its scores can differ, more so with fewer cells.
    """
    X = check_array(X, accept_sparse=False, ensure_2d=True)
    n_clusters = len(np.unique(labels))
    labels_pred = _compute_clustering_kmeans(X, n_clusters)
    ami, ari = _balanced_ami_ari(labels, labels_pred)

    return {"ami": ami, "ari": ari}


def balanced_ami_ari_cluster_labels_leiden(
    X: NeighborsResults,
    labels: np.ndarray,
    optimize_resolution: bool = True,
    resolution: float = 1.0,
    n_jobs: int = 1,
    seed: int = 42,
) -> dict[str, float]:
    """Compute class-balanced ami and ari between leiden clusters and labels :cite:p:`maan2024characterizing`.

    The plain scores weight each label by its number of cells, so losing a rare cell type hardly changes
    them. Here every label is first rescaled to the same number of cells, so that each one counts equally.
    See :func:`~scib_metrics.balanced_ami_ari_cluster_labels_kmeans` for a caveat on labels with few cells.

    Parameters
    ----------
    X
        A :class:`~scib_metrics.nearest_neighbors.NeighborsResults` object.
    labels
        Array of shape (n_cells,) representing label values
    optimize_resolution
        Whether to optimize the resolution parameter of leiden clustering by searching over
        10 values. The resolution with the highest balanced ami is used.
    resolution
        Resolution parameter of leiden clustering. Only used if optimize_resolution is False.
    n_jobs
        Number of jobs for parallelizing resolution optimization via joblib. If -1, all CPUs
        are used.
    seed
        Seed used for reproducibility of clustering.

    Returns
    -------
    ami
        Balanced adjusted mutual information score
    ari
        Balanced adjusted rand index score
    """
    ami, ari = _score_leiden_clusters(
        _compute_balanced_ami_ari_cluster_labels, X, labels, optimize_resolution, resolution, n_jobs, seed
    )

    return {"ami": ami, "ari": ari}
