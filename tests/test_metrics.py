import anndata
import igraph
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from harmonypy import compute_lisi as harmonypy_lisi
from scib.metrics import isolated_labels_asw
from scipy.spatial.distance import cdist as sp_cdist
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans as SKMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_samples as sk_silhouette_samples
from sklearn.metrics.pairwise import pairwise_distances_argmin
from sklearn.neighbors import NearestNeighbors

import scib_metrics
from scib_metrics.nearest_neighbors import NeighborsResults
from tests.utils.data import dummy_x_labels, dummy_x_labels_batch

scib_metrics.settings.jax_fix_no_kernel_image()


def test_package_has_version():
    scib_metrics.__version__


def test_cdist():
    x = jnp.array([[1, 2], [3, 4]])
    y = jnp.array([[5, 6], [7, 8]])
    assert np.allclose(scib_metrics.utils.cdist(x, y), sp_cdist(x, y))


def test_cdist_cosine():
    x = jnp.array([[1, 2], [3, 4]])
    y = jnp.array([[5, 6], [7, 8]])
    assert np.allclose(scib_metrics.utils.cdist(x, y, metric="cosine"), sp_cdist(x, y, metric="cosine"), atol=1e-5)


def test_pdist():
    x = jnp.array([[1, 2], [3, 4]])
    assert np.allclose(scib_metrics.utils.pdist_squareform(x), squareform(pdist(x)))


def test_silhouette_samples():
    X, labels = dummy_x_labels()
    assert np.allclose(scib_metrics.utils.silhouette_samples(X, labels), sk_silhouette_samples(X, labels), atol=1e-5)


def test_silhouette_label():
    X, labels = dummy_x_labels()
    score = scib_metrics.silhouette_label(X, labels)
    assert score > 0
    scib_metrics.silhouette_label(X, labels, rescale=False)


def test_silhouette_batch():
    X, labels, batch = dummy_x_labels_batch()
    score = scib_metrics.silhouette_batch(X, labels, batch)
    assert score > 0
    scib_metrics.silhouette_batch(X, labels, batch)


def test_silhouette_batch_single_batch_raises():
    X, labels = dummy_x_labels()
    batch = np.zeros(labels.shape[0], dtype=int)
    with pytest.raises(ValueError, match="single batch"):
        scib_metrics.silhouette_batch(X, labels, batch)


def test_compute_simpson_index():
    X, labels = dummy_x_labels()
    D = scib_metrics.utils.cdist(X, X)
    nbrs = NearestNeighbors(n_neighbors=30, algorithm="kd_tree").fit(X)
    D, knn_idx = nbrs.kneighbors(X)
    row_idx = np.arange(X.shape[0])[:, None]
    scib_metrics.utils.compute_simpson_index(
        jnp.array(D), jnp.array(knn_idx), jnp.array(row_idx), jnp.array(labels), len(np.unique(labels))
    )


@pytest.mark.parametrize("n_neighbors", [30, 60, 72])
def test_lisi_knn(n_neighbors):
    perplexity = n_neighbors // 3
    X, labels = dummy_x_labels()
    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1, algorithm="kd_tree").fit(X)
    dists, inds = nbrs.kneighbors(X)
    dists, inds = dists[:, 1:], inds[:, 1:]
    neigh_results = NeighborsResults(indices=inds, distances=dists)
    lisi_res = scib_metrics.lisi_knn(neigh_results, labels, perplexity=perplexity)
    harmonypy_lisi_res = harmonypy_lisi(
        X, pd.DataFrame(labels, columns=["labels"]), label_colnames=["labels"], perplexity=perplexity
    )[:, 0]
    np.testing.assert_allclose(lisi_res, harmonypy_lisi_res, rtol=5e-5, atol=5e-5)


def test_ilisi_clisi_knn():
    X, labels, batches = dummy_x_labels_batch(x_is_neighbors_results=True)
    scib_metrics.ilisi_knn(X, batches, perplexity=10)
    scib_metrics.clisi_knn(X, labels, perplexity=10)


def test_nmi_ari_cluster_labels_kmeans():
    X, labels = dummy_x_labels()
    out = scib_metrics.nmi_ari_cluster_labels_kmeans(X, labels)
    nmi, ari = out["nmi"], out["ari"]
    assert isinstance(nmi, float)
    assert isinstance(ari, float)


def test_nmi_ari_cluster_labels_leiden_parallel():
    X, labels = dummy_x_labels(symmetric_positive=True, x_is_neighbors_results=True)
    out = scib_metrics.nmi_ari_cluster_labels_leiden(X, labels, optimize_resolution=True, n_jobs=2)
    nmi, ari = out["nmi"], out["ari"]
    assert isinstance(nmi, float)
    assert isinstance(ari, float)


def test_nmi_ari_cluster_labels_leiden_single_resolution():
    X, labels = dummy_x_labels(symmetric_positive=True, x_is_neighbors_results=True)
    out = scib_metrics.nmi_ari_cluster_labels_leiden(X, labels, optimize_resolution=False, resolution=0.1)
    nmi, ari = out["nmi"], out["ari"]
    assert isinstance(nmi, float)
    assert isinstance(ari, float)


def test_nmi_ari_cluster_labels_leiden_reproducibility():
    X, labels = dummy_x_labels(symmetric_positive=True, x_is_neighbors_results=True)
    out1 = scib_metrics.nmi_ari_cluster_labels_leiden(X, labels, optimize_resolution=False, resolution=3.0)
    out2 = scib_metrics.nmi_ari_cluster_labels_leiden(X, labels, optimize_resolution=False, resolution=3.0)
    nmi1, ari1 = out1["nmi"], out1["ari"]
    nmi2, ari2 = out2["nmi"], out2["ari"]
    assert nmi1 == nmi2
    assert ari1 == ari2


def test_leiden_graph_construction():
    X, _ = dummy_x_labels(symmetric_positive=True, x_is_neighbors_results=True)
    conn_graph = X.knn_graph_connectivities
    g = igraph.Graph.Weighted_Adjacency(conn_graph, mode="directed")
    g.to_undirected(mode="each")
    sc_g = sc._utils.get_igraph_from_adjacency(conn_graph, directed=False)
    assert g.isomorphic(sc_g)
    np.testing.assert_equal(g.es["weight"], sc_g.es["weight"])


def test_isolated_labels():
    X, labels, batch = dummy_x_labels_batch()
    pred = scib_metrics.isolated_labels(X, labels, batch)
    adata = anndata.AnnData(X)
    adata.obsm["embed"] = X
    adata.obs["batch"] = batch
    adata.obs["labels"] = labels
    target = isolated_labels_asw(adata, "labels", "batch", "embed", iso_threshold=5)
    np.testing.assert_allclose(np.array(pred), np.array(target))


def test_kmeans():
    centers = np.array([[1, 1], [-1, -1], [1, -1]]) * 2
    len(centers)
    X, labels_true = make_blobs(n_samples=3000, centers=centers, cluster_std=0.7, random_state=42)

    kmeans = scib_metrics.utils.KMeans(n_clusters=3)
    kmeans.fit(X)
    assert kmeans.labels_.shape == (X.shape[0],)

    skmeans = SKMeans(n_clusters=3, n_init=1, random_state=0)
    skmeans.fit(X)
    sk_inertia = np.array([skmeans.inertia_])
    jax_inertia = np.array([kmeans.inertia_])
    np.testing.assert_allclose(sk_inertia, jax_inertia, rtol=5e-3)

    # Reorder cluster centroids between methods and measure accuracy
    k_means_cluster_centers = kmeans.cluster_centroids_
    order = pairwise_distances_argmin(kmeans.cluster_centroids_, skmeans.cluster_centers_)
    sk_means_cluster_centers = skmeans.cluster_centers_[order]

    k_means_labels = pairwise_distances_argmin(X, k_means_cluster_centers)
    sk_means_labels = pairwise_distances_argmin(X, sk_means_cluster_centers)

    accuracy = (k_means_labels == sk_means_labels).sum() / len(k_means_labels)
    assert accuracy > 0.995


def test_kbet():
    X, _, batch = dummy_x_labels_batch(x_is_neighbors_results=True)
    acc_rate, stats, pvalues = scib_metrics.kbet(X, batch)
    assert isinstance(acc_rate, float)
    assert len(stats) == X.indices.shape[0]
    assert len(pvalues) == X.indices.shape[0]


def test_kbet_single_batch_raises():
    X, _ = dummy_x_labels(x_is_neighbors_results=True)
    batch = np.zeros(X.indices.shape[0], dtype=int)
    with pytest.raises(ValueError, match="at least two batches"):
        scib_metrics.kbet(X, batch)


def test_kbet_per_label():
    X, labels, batch = dummy_x_labels_batch(x_is_neighbors_results=True)
    score = scib_metrics.kbet_per_label(X, batch, labels)
    assert isinstance(score, float)


def test_kbet_per_label_diffusion_n_comps_not_mutated_across_labels(monkeypatch):
    rng = np.random.default_rng(42)
    # Small cluster (12 cells), single-component large cluster (80 cells),
    # and two-component large cluster (two well-separated 40-cell subclusters)
    X_small = rng.normal(loc=0.0, scale=0.5, size=(12, 10))
    X_large_single = rng.normal(loc=20.0, scale=0.5, size=(80, 10))
    X_large_multi = np.vstack(
        [
            rng.normal(loc=40.0, scale=0.5, size=(40, 10)),
            rng.normal(loc=60.0, scale=0.5, size=(40, 10)),
        ]
    )
    X = np.vstack([X_small, X_large_single, X_large_multi])
    batches = np.array([0, 1] * 6 + [0, 1] * 40 + [0, 1] * 40)
    nbrs = NearestNeighbors(n_neighbors=15).fit(X)
    dists, inds = nbrs.kneighbors(X)
    nn_res = NeighborsResults(indices=inds, distances=dists)

    recorded_n_comps = []
    orig_diffusion_nn = scib_metrics.metrics._kbet.diffusion_nn

    def spy_diffusion_nn(conn_graph, k, n_comps=100):
        recorded_n_comps.append((conn_graph.shape[0], n_comps))
        return orig_diffusion_nn(conn_graph, k=k, n_comps=n_comps)

    monkeypatch.setattr(scib_metrics.metrics._kbet, "diffusion_nn", spy_diffusion_nn)

    labels_small_first = np.array(["A_small"] * 12 + ["B_single"] * 80 + ["C_multi"] * 80)
    _, df_small_first = scib_metrics.kbet_per_label(
        nn_res, batches, labels_small_first, diffusion_n_comps=50, return_df=True
    )
    assert recorded_n_comps == [(12, 11), (80, 50), (80, 50)]

    recorded_n_comps.clear()
    labels_small_last = np.array(["Z_small"] * 12 + ["B_single"] * 80 + ["C_multi"] * 80)
    _, df_small_last = scib_metrics.kbet_per_label(
        nn_res, batches, labels_small_last, diffusion_n_comps=50, return_df=True
    )
    assert recorded_n_comps == [(80, 50), (80, 50), (12, 11)]

    scores_first = df_small_first.set_index("cluster")["kBET"]
    scores_last = df_small_last.set_index("cluster")["kBET"]
    assert scores_first["B_single"] == pytest.approx(scores_last["B_single"])
    assert scores_first["C_multi"] == pytest.approx(scores_last["C_multi"])


def test_graph_connectivity():
    X, labels = dummy_x_labels(symmetric_positive=True, x_is_neighbors_results=True)
    metric = scib_metrics.graph_connectivity(X, labels)
    assert isinstance(metric, float)


def test_graph_connectivity_uses_symmetric_graph():
    # Cell 3 is far away: its neighbors are 0-2, but it is in no one's kNN.
    # On the directed kNN graph it would be its own strongly connected component
    # (score 3/4); on the symmetric connectivities graph (as in scib) it is connected.
    pts = np.array([0.0, 1.0, 2.0, 10.0])
    indices = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0], [3, 2, 1]])
    distances = np.abs(pts[:, None] - pts[indices])
    X = NeighborsResults(indices=indices, distances=distances)
    labels = np.zeros(4, dtype=int)
    assert scib_metrics.graph_connectivity(X, labels) == pytest.approx(1.0)
