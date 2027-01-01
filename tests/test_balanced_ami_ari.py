import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

import scib_metrics
from scib_metrics.metrics._nmi_ari import _balance_classes, _balanced_ami_ari, _compute_clustering_leiden
from scib_metrics.nearest_neighbors import pynndescent
from scib_metrics.utils import KMeans
from tests.utils.data import dummy_x_labels


def _labels_from_table(table):
    """Label pairs with the given contingency table (rows are true classes, columns are clusters)."""
    table = np.asarray(table)
    classes, clusters = np.indices(table.shape)
    return np.repeat(classes, table.ravel()), np.repeat(clusters, table.ravel())


def _textbook_ami_ari(table):
    """AMI and ARI of an integer table from their definitions, without sklearn."""
    table = np.asarray(table)
    n, a, b = table.sum(), table.sum(axis=1), table.sum(axis=0)

    def pairs(x):
        return (x * (x - 1) / 2).sum()

    expected = pairs(a) * pairs(b) / pairs(n)
    ari = (pairs(table) - expected) / ((pairs(a) + pairs(b)) / 2 - expected)

    def information(k, a_i, b_j):
        return k / n * np.log(n * k / (a_i * b_j))

    rows, cols = np.nonzero(table)
    mi = information(table[rows, cols], a[rows], b[cols]).sum()
    emi = 0
    for a_i in a:
        for b_j in b:
            k = np.arange(1, min(a_i, b_j) + 1)
            emi += (hypergeom.pmf(k, n, a_i, b_j) * information(k, a_i, b_j)).sum()
    entropies = [-(m / n * np.log(m / n)).sum() for m in (a, b)]
    return (mi - emi) / (np.mean(entropies) - emi), ari


def _blobs(sizes, same_center=()):
    """Well separated blobs; classes in `same_center` are drawn from the location of the first one."""
    centers = np.eye(len(sizes), 10) * 20
    for i in same_center[1:]:
        centers[i] = centers[same_center[0]]
    X, labels = make_blobs(sizes, centers=centers, random_state=0)
    return X.astype(np.float32), labels


# The expected tables are written by hand. The mean class size is 40 in the first case and 32 in the second, and
# every rescaled count is a whole number. The scores are those of the authors' package, balanced-clustering 0.1.0.
@pytest.mark.parametrize(
    "table, balanced_table, reference_ami, reference_ari",
    [
        (
            [[10, 10, 0], [0, 30, 10], [0, 15, 45]],
            [[20, 20, 0], [0, 30, 10], [0, 10, 30]],
            0.37413719627495506,
            0.2691914022517912,
        ),
        ([[60, 0], [0, 30], [0, 6]], [[32, 0], [0, 32], [0, 32]], 0.7303602623455882, 0.5662100456621004),
    ],
)
def test_balanced_ami_ari_known_values(table, balanced_table, reference_ami, reference_ari):
    scores = _balanced_ami_ari(*_labels_from_table(table))
    np.testing.assert_allclose(scores, _textbook_ami_ari(balanced_table), rtol=1e-10)
    np.testing.assert_allclose(scores, (reference_ami, reference_ari), rtol=1e-10)


def test_balanced_ami_ari_equal_class_sizes_match_sklearn():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(5), 60)
    labels_pred = np.where(rng.random(300) < 0.6, labels, rng.integers(0, 7, 300))
    ami, ari = _balanced_ami_ari(labels, labels_pred)
    np.testing.assert_allclose(ami, adjusted_mutual_info_score(labels, labels_pred), rtol=1e-12)
    np.testing.assert_allclose(ari, adjusted_rand_score(labels, labels_pred), rtol=1e-12)


def test_balanced_ami_ari_merged_rare_class():
    # Three classes of 1000 and a class of 30 that ends up in the cluster of another class.
    labels, labels_pred = _labels_from_table([[1000, 0, 0], [0, 1000, 0], [0, 0, 1000], [0, 0, 30]])
    ami, ari = _balanced_ami_ari(labels, labels_pred)
    assert adjusted_mutual_info_score(labels, labels_pred) > 0.97
    assert adjusted_rand_score(labels, labels_pred) > 0.97
    assert ami < 0.87
    # Merging two of four equally large classes gives an ARI of 5/7 in the limit of many cells.
    np.testing.assert_allclose(ari, 5 / 7, atol=1e-3)


def test_balanced_ami_ari_whole_cells():
    # The mean class size is 5, so the first row becomes 2.78, 1.67 and 0.56 cells. Rounding down gives 2, 1 and 0,
    # and the two cells left over go to the largest remainders. Rounding to nearest would give 6 cells.
    scores = _balanced_ami_ari(*_labels_from_table([[5, 3, 1], [1, 4, 0], [0, 0, 1]]))
    np.testing.assert_allclose(scores, _textbook_ami_ari([[3, 2, 0], [1, 4, 0], [0, 0, 5]]), rtol=1e-10)


def test_balanced_ami_ari_scattered_large_class():
    # Three classes of 3 cells have their own cluster, and each of the 391 cells of the last class is alone in one.
    # Every class is rescaled to 100 cells. Rounding each count to nearest would drop the last class and score 1.
    labels = np.repeat([0, 1, 2, 3], [3, 3, 3, 391])
    labels_pred = np.r_[labels[:9], np.arange(3, 394)]
    balanced_table = np.zeros((4, 103), dtype=int)
    balanced_table[[0, 1, 2], [0, 1, 2]] = 100
    balanced_table[3, 3:] = 1
    scores = _balanced_ami_ari(labels, labels_pred)
    np.testing.assert_allclose(scores, _textbook_ami_ari(balanced_table), rtol=1e-10)
    assert max(scores) < 0.9


def test_balance_classes_gives_every_class_the_same_size():
    rng = np.random.default_rng(0)
    table = np.array([rng.multinomial(size, rng.dirichlet(np.ones(50))) for size in np.arange(1, 400)])
    balanced_labels, _ = _balance_classes(*_labels_from_table(table))
    np.testing.assert_array_equal(np.bincount(balanced_labels), 200)


def test_balanced_ami_ari_ignores_cluster_numbers():
    # Few cells per class and cluster, so that many remainders tie.
    rng = np.random.default_rng(0)
    table = rng.multinomial([40, 40, 30, 12, 6, 2], np.ones(12) / 12)
    expected = _balanced_ami_ari(*_labels_from_table(table))
    for _ in range(20):
        scores = _balanced_ami_ari(*_labels_from_table(table[:, rng.permutation(12)]))
        np.testing.assert_allclose(scores, expected, rtol=1e-12)


def test_balanced_ami_ari_ignores_label_names():
    rng = np.random.default_rng(0)
    labels = rng.choice(4, 500, p=[0.6, 0.25, 0.1, 0.05])
    labels_pred = np.where(rng.random(500) < 0.7, labels, rng.integers(0, 6, 500))
    expected = _balanced_ami_ari(labels, labels_pred)
    names = np.array(["NK", "B", "T", "pDC"])[labels]
    renamed_pred = rng.permutation(6)[labels_pred]
    for renamed in (names, names.astype(object), pd.Series(names), pd.Series(names, dtype="category")):
        np.testing.assert_allclose(_balanced_ami_ari(renamed, renamed_pred), expected, rtol=1e-12)


def test_balanced_ami_ari_random_clusters_score_near_zero():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1, 2], [2000, 500, 100])
    scores = [_balanced_ami_ari(labels, rng.integers(0, 5, labels.size)) for _ in range(50)]
    np.testing.assert_allclose(np.mean(scores, axis=0), 0, atol=0.01)


@pytest.mark.parametrize(
    "labels, labels_pred, expected",
    [
        ([0] * 9 + [1], [5] * 9 + [3], 1),  # perfect agreement with a singleton class
        ([0, 1, 2, 3], [0, 1, 2, 3], 1),  # only singleton classes
        ([0] * 10, [0] * 10, 1),  # one class, one cluster
        ([0] * 10, [0] * 5 + [1] * 5, 0),  # one class, two clusters
        ([0] * 9 + [1], [0] * 10, 0),  # two classes, one cluster
    ],
)
def test_balanced_ami_ari_edge_cases(labels, labels_pred, expected):
    np.testing.assert_allclose(_balanced_ami_ari(np.array(labels), np.array(labels_pred)), expected, atol=1e-12)


def test_balanced_ami_ari_invalid_labels():
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        _balanced_ami_ari(np.zeros(10), np.zeros(9))
    with pytest.raises(ValueError, match="NaN"):
        _balanced_ami_ari(np.array([0.0, 1.0, np.nan]), np.zeros(3))
    with pytest.raises(ValueError, match="must be 1D"):
        _balanced_ami_ari(pd.DataFrame({"cell_type": ["T", "B", "B"]}), np.zeros(3))


def test_balanced_ami_ari_cluster_labels_kmeans():
    X, labels = _blobs([300, 200, 20])
    assert scib_metrics.balanced_ami_ari_cluster_labels_kmeans(X, labels) == pytest.approx({"ami": 1.0, "ari": 1.0})


def test_balanced_ami_ari_cluster_labels_kmeans_merged_rare_class():
    X, labels = _blobs([300, 300, 300, 20], same_center=(2, 3))
    plain = scib_metrics.nmi_ari_cluster_labels_kmeans(X, labels)
    balanced = scib_metrics.balanced_ami_ari_cluster_labels_kmeans(X, labels)
    kmeans = KMeans(4)
    kmeans.fit(X)
    assert tuple(balanced.values()) == _balanced_ami_ari(labels, kmeans.labels_)
    assert balanced["ami"] < plain["nmi"] - 0.05
    assert balanced["ari"] < plain["ari"] - 0.05


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_balanced_ami_ari_cluster_labels_leiden(n_jobs):
    sizes = [300, 300, 300, 20]
    X, labels = _blobs(sizes)
    X_merged, _ = _blobs(sizes, same_center=(2, 3))
    kwargs = {"labels": labels, "n_jobs": n_jobs}
    nn, nn_merged = (pynndescent(x, n_neighbors=15, random_state=0) for x in (X, X_merged))
    assert scib_metrics.balanced_ami_ari_cluster_labels_leiden(nn, **kwargs) == pytest.approx({"ami": 1.0, "ari": 1.0})
    plain = scib_metrics.nmi_ari_cluster_labels_leiden(nn_merged, **kwargs)
    balanced = scib_metrics.balanced_ami_ari_cluster_labels_leiden(nn_merged, **kwargs)
    assert plain["ari"] > 0.95
    assert balanced["ari"] < 0.8


def test_balanced_ami_ari_cluster_labels_leiden_keeps_best_resolution():
    X, labels = dummy_x_labels(symmetric_positive=True, x_is_neighbors_results=True)
    fn = scib_metrics.balanced_ami_ari_cluster_labels_leiden
    # With this seed the best ami and the best ari are at different resolutions, so picking by ari would fail.
    fixed = [fn(X, labels, optimize_resolution=False, resolution=r / 5, seed=3) for r in range(1, 11)]
    assert fn(X, labels, seed=3) == max(fixed, key=lambda scores: scores["ami"])


def test_balanced_ami_ari_cluster_labels_leiden_uses_resolution_and_seed():
    X, labels = dummy_x_labels(symmetric_positive=True, x_is_neighbors_results=True)
    fn = scib_metrics.balanced_ami_ari_cluster_labels_leiden
    params = [(0.6, 0), (1.4, 0), (1.4, 1)]
    scores = [tuple(fn(X, labels, optimize_resolution=False, resolution=r, seed=s).values()) for r, s in params]
    clusters = [_compute_clustering_leiden(X.knn_graph_connectivities, r, s) for r, s in params]
    assert scores == [_balanced_ami_ari(labels, labels_pred) for labels_pred in clusters]
    assert len(set(scores)) == len(params)
