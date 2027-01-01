import pandas as pd
import pytest

import scib_metrics
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
from scib_metrics.nearest_neighbors import jax_approx_min_k, pynndescent
from tests.utils.data import dummy_benchmarker_adata


def test_benchmarker():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
        batch_correction_metrics=BatchCorrection(),
        bio_conservation_metrics=BioConservation(),
    )
    bm.benchmark()
    results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    bm.plot_results_table()


def test_plot_results_table_bar_label_colors():
    """A label inside a bar contrasts with the bar; one after a short bar keeps the default text color."""
    import matplotlib as mpl
    from plottable.font import contrasting_font_color

    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(ad, batch_key, labels_key, emb_keys)
    bm.benchmark()
    tab = bm.plot_results_table(show=False)
    n_outside = 0
    for col in ("Batch correction", "Bio conservation", "Total"):
        for cell in tab.get_column(col).cells:
            value = float(cell.content)
            (text,) = cell.axes_inset.texts
            if text.get_position()[0] < value:
                expected = contrasting_font_color(mpl.cm.YlGnBu(value))
            else:
                expected = mpl.rcParams["text.color"]
                n_outside += 1
            assert mpl.colors.same_color(text.get_color(), expected), (col, value, text.get_color())
    assert n_outside > 0, "no label after a bar: the test data does not cover that case"


def test_benchmarker_default():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
    )
    bm.benchmark()
    results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    bm.plot_results_table()


def test_benchmarker_custom_metric_booleans():
    bioc = BioConservation(
        isolated_labels=False, nmi_ari_cluster_labels_leiden=False, silhouette_label=False, clisi_knn=True
    )
    bc = BatchCorrection(kbet_per_label=False, graph_connectivity=False, ilisi_knn=True)
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(ad, batch_key, labels_key, emb_keys, batch_correction_metrics=bc, bio_conservation_metrics=bioc)
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    assert isinstance(results, pd.DataFrame)
    assert "isolated_labels" not in results.columns
    assert "nmi_ari_cluster_labels_leiden" not in results.columns
    assert "silhouette_label" not in results.columns
    assert "clisi_knn" in results.columns
    assert "kbet_per_label" not in results.columns
    assert "graph_connectivity" not in results.columns
    assert "ilisi_knn" in results.columns
    assert "bras" in results.columns
    assert "sbee" not in results.columns


def test_benchmarker_sbee_disabled():
    bc = BatchCorrection(sbee=False)
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(ad, batch_key, labels_key, emb_keys, batch_correction_metrics=bc, bio_conservation_metrics=None)
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    assert "sbee" not in results.columns


def test_benchmarker_balanced_ami_ari_is_opt_in():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    balanced = {
        "balanced_ami_ari_cluster_labels_leiden": {"Balanced Leiden AMI", "Balanced Leiden ARI"},
        "balanced_ami_ari_cluster_labels_kmeans": {"Balanced KMeans AMI", "Balanced KMeans ARI"},
    }
    results = {}
    for bioc in (BioConservation(), BioConservation(**dict.fromkeys(balanced, True))):
        bm = Benchmarker(ad, batch_key, labels_key, emb_keys[:2], bio_conservation_metrics=bioc)
        bm.benchmark()
        results[bioc] = bm.get_results()
        bm.plot_results_table(show=False)
    default, opted_in = results.values()
    assert set(opted_in.columns) - set(default.columns) == set.union(*balanced.values())
    shared = default.columns.drop(["Bio conservation", "Total"])
    pd.testing.assert_frame_equal(opted_in[shared], default[shared])

    X, labels = ad.obsm[emb_keys[0]], ad.obs[labels_key]
    neighbors = pynndescent(X, n_neighbors=90, random_state=0).subset_neighbors(15)
    leiden = scib_metrics.balanced_ami_ari_cluster_labels_leiden(neighbors, labels)
    kmeans = scib_metrics.balanced_ami_ari_cluster_labels_kmeans(X, labels)
    for name, scores in {"Leiden": leiden, "KMeans": kmeans}.items():
        for score, value in scores.items():
            assert opted_in.loc[emb_keys[0], f"Balanced {name} {score.upper()}"] == value


def test_benchmarker_custom_metric_callable():
    bioc = BioConservation(clisi_knn={"perplexity": 10})
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad, batch_key, labels_key, emb_keys, bio_conservation_metrics=bioc, batch_correction_metrics=BatchCorrection()
    )
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    assert "clisi_knn" in results.columns


def test_benchmarker_custom_near_neighs():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
        bio_conservation_metrics=BioConservation(),
        batch_correction_metrics=BatchCorrection(),
    )
    bm.prepare(neighbor_computer=jax_approx_min_k)
    bm.benchmark()
    results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    bm.plot_results_table()


@pytest.mark.parametrize("solver", ["arpack", "randomized"])
def test_benchmarker_different_solvers(solver):
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(ad, batch_key, labels_key, emb_keys, solver=solver)
    bm.benchmark()
    results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    bm.plot_results_table()


def test_benchmarker_min_max_scale():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
        batch_correction_metrics=BatchCorrection(),
        bio_conservation_metrics=BioConservation(),
    )
    bm.benchmark()
    results = bm.get_results(min_max_scale=True)
    assert isinstance(results, pd.DataFrame)
    assert (results.loc["Metric Type", ["Batch correction", "Bio conservation", "Total"]] == "Aggregate score").all()
    bm.plot_results_table(min_max_scale=True, show=False)


def test_benchmarker_plot_results_table_into_ax(tmp_path):
    import matplotlib.pyplot as plt

    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(ad, batch_key, labels_key, emb_keys)
    bm.benchmark()
    fig, ax = plt.subplots()
    figures = plt.get_fignums()
    tab = bm.plot_results_table(ax=ax, save_dir=str(tmp_path))
    assert tab.ax is ax
    assert plt.get_fignums() == figures
    assert not any(tmp_path.iterdir())
    plt.close(fig)
