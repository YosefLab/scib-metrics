import gc
import os
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import Enum
from functools import partial
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from plottable import ColumnDefinition, Table
from plottable.cmap import normed_cmap
from plottable.font import contrasting_font_color
from plottable.plots import bar
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

import scib_metrics
from scib_metrics.nearest_neighbors import NeighborsResults, pynndescent

Kwargs = dict[str, Any]
MetricType = bool | Kwargs

# Sentinel used to detect when spatial_conservation_metrics was not explicitly
# passed so that it can be auto-derived from spatial_key.
_SPATIAL_UNSET: object = object()

_LABELS = "labels"
_BATCH = "batch"
_X_PRE = "X_pre"
_SPATIAL = "spatial"
_SPATIAL_SAMPLE = "spatial_sample"
_SPATIAL_NEIGHBORS = "spatial_neighbors"
_X_EXPR = "X_expr_pre"  # pre-integrated PCA stored for niche metrics
_METRIC_TYPE = "Metric Type"
_AGGREGATE_SCORE = "Aggregate score"
_REGION_SCORE = "Region conservation"

# Mapping of metric fn names to clean DataFrame column names
metric_name_cleaner = {
    "silhouette_label": "Silhouette label",
    "silhouette_batch": "Silhouette batch",
    "isolated_labels": "Isolated labels",
    "nmi_ari_cluster_labels_leiden_nmi": "Leiden NMI",
    "nmi_ari_cluster_labels_leiden_ari": "Leiden ARI",
    "nmi_ari_cluster_labels_kmeans_nmi": "KMeans NMI",
    "nmi_ari_cluster_labels_kmeans_ari": "KMeans ARI",
    "clisi_knn": "cLISI",
    "ilisi_knn": "iLISI",
    "kbet_per_label": "KBET",
    "bras": "BRAS",
    "graph_connectivity": "Graph connectivity",
    "pcr_comparison": "PCR comparison",
    # Coordinate preservation
    "spatial_mrre": "MRRE",
    "spatial_knn_overlap": "kNN overlap",
    "spatial_distance_correlation": "Distance corr.",
    "spatial_morans_i": "Moran's I",
    # Niche preservation
    "spatial_niche_knn_overlap": "Niche kNN",
    "spatial_neighbor_knn_overlap": "Graph kNN",
    # Domain boundary
    "spatial_pas": "PAS",
    "spatial_chaos": "CHAOS",
    "sbee": "sBEE",
}


@dataclass(frozen=True)
class BioConservation:
    """Specification of bio conservation metrics to run in the pipeline.

    Metrics can be included using a boolean flag. Custom keyword args can be
    used by passing a dictionary here. Keyword args should not set data-related
    parameters, such as `X` or `labels`.
    """

    isolated_labels: MetricType = True
    nmi_ari_cluster_labels_leiden: MetricType = False
    nmi_ari_cluster_labels_kmeans: MetricType = True
    silhouette_label: MetricType = True
    clisi_knn: MetricType = True


@dataclass(frozen=True)
class BatchCorrection:
    """Specification of which batch correction metrics to run in the pipeline.

    Metrics can be included using a boolean flag. Custom keyword args can be
    used by passing a dictionary here. Keyword args should not set data-related
    parameters, such as `X` or `labels`.
    """

    bras: MetricType = True
    ilisi_knn: MetricType = True
    kbet_per_label: MetricType = True
    graph_connectivity: MetricType = True
    pcr_comparison: MetricType = True
    sbee: MetricType = False


@dataclass(frozen=True)
class CoordinatePreservation:
    """Coordinate-preservation metrics: does the latent reproduce XY geometry.

    These metrics compare each model's latent representation directly against
    the physical spot coordinates.  They are most meaningful for spatial graph
    autoencoders (STAGATE-style) whose latent is explicitly trained as a
    surrogate for tissue coordinates.

    For models like scVIVA, resolVI, gimVI, or DestVI — where the latent
    captures expression state, niche structure, denoising, or deconvolution —
    these metrics measure a property the model was not trained to optimise.
    Use :class:`NichePreservation` and :class:`DomainBoundary` instead to
    assess those models on their intended objectives.

    All scores are in ``[0, 1]`` with higher better.

    Metrics (all higher = better):

    * ``spatial_mrre`` — 1 minus normalised mean relative rank error of
      spatial neighbours in the latent space, chance-corrected.
    * ``spatial_knn_overlap`` — chance-normalised overlap of spatial vs.
      latent k-NN sets per spot.
    * ``spatial_distance_correlation`` — Spearman correlation of pairwise
      spatial vs. latent distances, clipped to ``[0, 1]``.
    * ``spatial_morans_i`` — mean Moran's I of latent dimensions using the
      spatial weight graph, clipped to ``[0, 1]``.
    """

    spatial_mrre: MetricType = True
    spatial_knn_overlap: MetricType = True
    spatial_distance_correlation: MetricType = True
    spatial_morans_i: MetricType = True


# Backward-compatible alias — ``SpatialConservation`` maps to the coordinate-
# preservation axis so that existing code continues to work unchanged.
SpatialConservation = CoordinatePreservation


@dataclass(frozen=True)
class NichePreservation:
    """Niche-preservation metrics: does the latent capture microenvironment.

    Asks whether cells that share a similar local microenvironment (similar
    average expression of spatial neighbours) are also close in latent space.
    This is a direct measure of what niche-aware models such as scVIVA are
    trained to do, and provides a complementary axis to raw coordinate
    preservation.

    Niche features are computed as the mean pre-integrated embedding (PCA)
    of spatial neighbours, keeping them low-dimensional and independent of
    the model being evaluated.

    Metrics (all higher = better):

    * ``spatial_niche_knn_overlap`` — chance-normalised overlap of niche-
      feature k-NN vs. latent k-NN per spot.
    * ``spatial_neighbor_knn_overlap`` — chance-normalised overlap of a
      supplied spatial graph/neighbour-index matrix vs. latent k-NN per spot.
    """

    spatial_niche_knn_overlap: MetricType = True
    spatial_neighbor_knn_overlap: MetricType = False


@dataclass(frozen=True)
class DomainBoundary:
    """Domain-boundary metrics: do latent clusters align with tissue domains.

    Clusters the latent embedding with k-means and measures how spatially
    coherent the resulting domains are.  High scores indicate that
    latent-derived clusters occupy compact, contiguous patches of tissue
    rather than scattered fragments — directly relevant for models aimed at
    spatial domain identification.

    Metrics (all higher = better):

    * ``spatial_pas`` — 1 minus Proportion of Abnormal Spots; fraction of
      spatial neighbours in the same cluster (higher = more coherent).
    * ``spatial_chaos`` — 1 minus normalised mean intra-cluster spatial
      distance (higher = more spatially compact clusters).
    """

    spatial_pas: MetricType = True
    spatial_chaos: MetricType = True


class MetricAnnDataAPI(Enum):
    """Specification of the AnnData API for a metric."""

    isolated_labels = lambda ad, fn: fn(ad.X, ad.obs[_LABELS], ad.obs[_BATCH])
    nmi_ari_cluster_labels_leiden = lambda ad, fn: fn(ad.uns["15_neighbor_res"], ad.obs[_LABELS])
    nmi_ari_cluster_labels_kmeans = lambda ad, fn: fn(ad.X, ad.obs[_LABELS])
    silhouette_label = lambda ad, fn: fn(ad.X, ad.obs[_LABELS])
    clisi_knn = lambda ad, fn: fn(ad.uns["90_neighbor_res"], ad.obs[_LABELS])
    graph_connectivity = lambda ad, fn: fn(ad.uns["15_neighbor_res"], ad.obs[_LABELS])
    bras = lambda ad, fn: fn(ad.X, ad.obs[_LABELS], ad.obs[_BATCH])
    pcr_comparison = lambda ad, fn: fn(ad.obsm[_X_PRE], ad.X, ad.obs[_BATCH], categorical=True)
    ilisi_knn = lambda ad, fn: fn(ad.uns["90_neighbor_res"], ad.obs[_BATCH])
    kbet_per_label = lambda ad, fn: fn(ad.uns["50_neighbor_res"], ad.obs[_BATCH], ad.obs[_LABELS])
    # Coordinate preservation — latent embedding vs physical XY coordinates
    spatial_mrre = lambda ad, fn: fn(ad.X, ad.obsm[_SPATIAL], sample_labels=ad.obs.get(_SPATIAL_SAMPLE))
    spatial_knn_overlap = lambda ad, fn: fn(ad.X, ad.obsm[_SPATIAL], sample_labels=ad.obs.get(_SPATIAL_SAMPLE))
    spatial_distance_correlation = lambda ad, fn: fn(ad.X, ad.obsm[_SPATIAL], sample_labels=ad.obs.get(_SPATIAL_SAMPLE))
    spatial_morans_i = lambda ad, fn: fn(ad.X, ad.obsm[_SPATIAL], sample_labels=ad.obs.get(_SPATIAL_SAMPLE))
    # Niche preservation — latent kNN vs niche-feature kNN (pre-integrated PCA)
    spatial_niche_knn_overlap = lambda ad, fn: fn(
        ad.X, ad.obsm[_SPATIAL], ad.obsm.get(_X_EXPR), sample_labels=ad.obs.get(_SPATIAL_SAMPLE)
    )
    spatial_neighbor_knn_overlap = lambda ad, fn: fn(
        ad.X, ad.obsm[_SPATIAL_NEIGHBORS], sample_labels=ad.obs.get(_SPATIAL_SAMPLE)
    )
    # Domain boundary — derived from k-means clustering of latent embedding
    spatial_pas = lambda ad, fn: fn(ad.X, ad.obsm[_SPATIAL], sample_labels=ad.obs.get(_SPATIAL_SAMPLE))
    spatial_chaos = lambda ad, fn: fn(ad.X, ad.obsm[_SPATIAL], sample_labels=ad.obs.get(_SPATIAL_SAMPLE))
    sbee = lambda ad, fn: fn(ad.uns["90_neighbor_res"], ad.X, ad.obs[_BATCH], ad.obs[_LABELS])


class Benchmarker:
    """Benchmarking pipeline for the single-cell integration task.

    Parameters
    ----------
    adata
        AnnData object containing the raw count data and integrated embeddings as obsm keys.
    batch_key
        Key in `adata.obs` that contains the batch information.
    label_key
        Key in `adata.obs` that contains the cell type labels.
    embedding_obsm_keys
        List of obsm keys that contain the embeddings to be benchmarked.
    bio_conservation_metrics
        Specification of which bio conservation metrics to run in the pipeline.
    batch_correction_metrics
        Specification of which batch correction metrics to run in the pipeline.
    spatial_conservation_metrics
        Specification of which spatial conservation metrics to run in the pipeline.
        Requires ``spatial_key`` to be set. MRRE, kNN overlap, distance correlation
        and Moran's I compare each embedding against ``adata.obsm[spatial_key]``
        to quantify spatial structure preservation.
    spatial_key
        Key in ``adata.obsm`` that contains the 2-D spatial coordinates (x, y).
        Typically ``"spatial"`` (Squidpy / Scanpy convention).
        When set, spatial conservation metrics are **automatically enabled**
        using the default :class:`SpatialConservation` configuration unless
        ``spatial_conservation_metrics`` is explicitly passed as ``None``
        to opt out.  Spatial metrics are never computed when this is ``None``.
    spatial_conservation_weight
        Weight of the spatial score (mean of the enabled spatial groups) in
        ``Total``. ``Total = (0.4 * batch + 0.6 * bio + w * spatial) / (1 + w)``,
        so it stays in ``[0, 1]``. Default ``0.0``: spatial scores are reported
        but do not change ``Total``.
    niche_preservation
        Optional :class:`NichePreservation` configuration. Off by default.
        Requires ``spatial_key``.
    domain_boundary
        Optional :class:`DomainBoundary` configuration. Off by default.
        Requires ``spatial_key``.
    spatial_sample_key
        Optional key in ``adata.obs`` identifying independent spatial samples
        or tissue sections. When provided, spatial, niche, and domain-boundary
        metrics are computed within each sample and averaged, preventing kNN
        graphs from connecting spots across unrelated coordinate frames.
    spatial_neighbor_key
        Optional key in ``adata.obsm`` containing an explicit spatial graph
        neighbour index matrix, such as scVIVA's ``"index_neighbor"``. Required
        when ``NichePreservation(spatial_neighbor_knn_overlap=True)`` is used.
    region_key
        Optional key in ``adata.obs`` containing spatial region labels (e.g.
        brain region, tissue zone).  When provided, bio-conservation and
        batch-correction metrics are re-computed **for each unique value in**
        ``label_key`` (typically cell type) using ``region_key`` as the label,
        then averaged across label values.  Results appear as
        "Region bio conservation" and "Region batch correction" aggregate
        columns.  This quantifies how well embeddings preserve regional
        identity *within* each cell type.
    pre_integrated_embedding_obsm_key
        Obsm key containing a non-integrated embedding of the data. If `None`, the embedding will be computed
        in the prepare step. See the notes below for more information.
    n_jobs
        Number of jobs to use for parallelization of neighbor search.
    progress_bar
        Whether to show a progress bar for :meth:`~scib_metrics.benchmark.Benchmarker.prepare` and
        :meth:`~scib_metrics.benchmark.Benchmarker.benchmark`.
    solver
        SVD solver to use during PCA. can help stability issues. Choose from: "arpack", "randomized" or "auto"

    Notes
    -----
    `adata.X` should contain a form of the data that is not integrated, but is normalized. The `prepare` method will
    use `adata.X` for PCA via :func:`~scanpy.tl.pca`, which also only uses features masked via `adata.var['highly_variable']`.

    See further usage examples in the following tutorial:

    1. :doc:`/notebooks/lung_example`
    """

    def __init__(
        self,
        adata: AnnData,
        batch_key: str,
        label_key: str,
        embedding_obsm_keys: list[str],
        bio_conservation_metrics: BioConservation | None = BioConservation(),
        batch_correction_metrics: BatchCorrection | None = BatchCorrection(),
        pre_integrated_embedding_obsm_key: str | None = None,
        n_jobs: int = 1,
        progress_bar: bool = True,
        solver: str = "arpack",
        spatial_conservation_metrics: CoordinatePreservation | None = _SPATIAL_UNSET,  # type: ignore[assignment]
        spatial_key: str | None = None,
        spatial_conservation_weight: float = 0.0,
        niche_preservation: NichePreservation | None = None,
        domain_boundary: DomainBoundary | None = None,
        spatial_sample_key: str | None = None,
        spatial_neighbor_key: str | None = None,
        region_key: str | None = None,
    ):
        self._adata = adata
        self._embedding_obsm_keys = embedding_obsm_keys
        self._pre_integrated_embedding_obsm_key = pre_integrated_embedding_obsm_key
        self._bio_conservation_metrics = bio_conservation_metrics
        self._batch_correction_metrics = batch_correction_metrics
        # Auto-enable coordinate preservation when spatial_key is provided and the
        # caller has not explicitly set spatial_conservation_metrics.
        if spatial_conservation_metrics is _SPATIAL_UNSET:
            spatial_conservation_metrics = CoordinatePreservation() if spatial_key is not None else None
        self._spatial_conservation_metrics = spatial_conservation_metrics
        self._niche_preservation = niche_preservation
        self._domain_boundary = domain_boundary
        self._spatial_key = spatial_key
        self._spatial_conservation_weight = spatial_conservation_weight
        self._results = pd.DataFrame(columns=list(self._embedding_obsm_keys) + [_METRIC_TYPE])
        self._emb_adatas = {}
        self._neighbor_values = (15, 50, 90)
        self._prepared = False
        self._benchmarked = False
        self._batch_key = batch_key
        self._label_key = label_key
        self._n_jobs = n_jobs
        self._progress_bar = progress_bar
        self._compute_neighbors = True
        self._solver = solver
        self._region_key = region_key
        self._spatial_sample_key = spatial_sample_key
        self._spatial_neighbor_key = spatial_neighbor_key
        if self._region_key is not None and self._region_key not in self._adata.obs.columns:
            raise ValueError(
                f"region_key '{self._region_key}' not found in adata.obs. "
                f"Available columns: {list(self._adata.obs.columns)}"
            )
        if self._spatial_sample_key is not None and self._spatial_sample_key not in self._adata.obs.columns:
            raise ValueError(
                f"spatial_sample_key '{self._spatial_sample_key}' not found in adata.obs. "
                f"Available columns: {list(self._adata.obs.columns)}"
            )
        if self._spatial_neighbor_key is not None and self._spatial_neighbor_key not in self._adata.obsm:
            raise ValueError(
                f"spatial_neighbor_key '{self._spatial_neighbor_key}' not found in adata.obsm. "
                f"Available keys: {list(self._adata.obsm.keys())}"
            )
        self._region_avg: dict[str, dict[str, float]] = {}
        self._region_emb_adatas: dict[str, dict[str, AnnData]] = {}

        _any_spatial = (
            self._spatial_conservation_metrics is not None
            or self._niche_preservation is not None
            or self._domain_boundary is not None
        )
        if self._bio_conservation_metrics is None and self._batch_correction_metrics is None and not _any_spatial:
            raise ValueError("At least one of batch, bio, or spatial metrics must be defined.")

        if self._spatial_conservation_metrics is not None and self._spatial_key is None:
            raise ValueError(
                "spatial_key must be provided when spatial_conservation_metrics is set. "
                "Typically this is 'spatial' (adata.obsm['spatial'])."
            )
        if self._niche_preservation is not None and self._spatial_key is None:
            raise ValueError(
                "spatial_key must be provided when niche_preservation is set. "
                "Typically this is 'spatial' (adata.obsm['spatial'])."
            )
        if (
            self._niche_preservation is not None
            and self._niche_preservation.spatial_neighbor_knn_overlap
            and self._spatial_neighbor_key is None
        ):
            raise ValueError(
                "spatial_neighbor_key must be provided when "
                "NichePreservation(spatial_neighbor_knn_overlap=True) is set."
            )
        if self._domain_boundary is not None and self._spatial_key is None:
            raise ValueError(
                "spatial_key must be provided when domain_boundary is set. "
                "Typically this is 'spatial' (adata.obsm['spatial'])."
            )

        if self._spatial_key is not None and self._spatial_key not in self._adata.obsm:
            raise ValueError(
                f"spatial_key '{self._spatial_key}' not found in adata.obsm. "
                f"Available keys: {list(self._adata.obsm.keys())}"
            )

        self._metric_collection_dict = {}
        if self._bio_conservation_metrics is not None:
            self._metric_collection_dict.update({"Bio conservation": self._bio_conservation_metrics})
        if self._batch_correction_metrics is not None:
            self._metric_collection_dict.update({"Batch correction": self._batch_correction_metrics})
        if self._spatial_conservation_metrics is not None:
            self._metric_collection_dict.update({"Coordinate preservation": self._spatial_conservation_metrics})
        if self._niche_preservation is not None:
            self._metric_collection_dict.update({"Niche preservation": self._niche_preservation})
        if self._domain_boundary is not None:
            self._metric_collection_dict.update({"Domain boundary": self._domain_boundary})

    def prepare(self, neighbor_computer: Callable[[np.ndarray, int], NeighborsResults] | None = None) -> None:
        """Prepare the data for benchmarking.

        Parameters
        ----------
        neighbor_computer
            Function that computes the neighbors of the data. If `None`, the neighbors will be computed
            with :func:`~scib_metrics.utils.nearest_neighbors.pynndescent`. The function should take as input
            the data and the number of neighbors to compute and return a :class:`~scib_metrics.utils.nearest_neighbors.NeighborsResults`
            object.
        """
        gc.collect()

        # Compute PCA
        if self._pre_integrated_embedding_obsm_key is None:
            # This is how scib does it
            # https://github.com/theislab/scib/blob/896f689e5fe8c57502cb012af06bed1a9b2b61d2/scib/metrics/pcr.py#L197
            try:
                import rapids_singlecell as rsc

                rsc.tl.pca(self._adata, svd_solver=self._solver)
            except ImportError:
                sc.tl.pca(self._adata, svd_solver=self._solver, mask_var=None)
            except Exception as exc:  # noqa: BLE001 - any RAPIDS failure falls back to scanpy
                warnings.warn(
                    f"RAPIDS PCA failed ({type(exc).__name__}: {exc}); falling back to scanpy PCA.",
                    UserWarning,
                    stacklevel=2,
                )
                sc.tl.pca(self._adata, svd_solver=self._solver, mask_var=None)
            self._pre_integrated_embedding_obsm_key = "X_pca"

        for emb_key in self._embedding_obsm_keys:
            self._emb_adatas[emb_key] = AnnData(self._adata.obsm[emb_key], obs=self._adata.obs)
            self._emb_adatas[emb_key].obs[_BATCH] = np.asarray(self._adata.obs[self._batch_key].values)
            self._emb_adatas[emb_key].obs[_LABELS] = np.asarray(self._adata.obs[self._label_key].values)
            self._emb_adatas[emb_key].obsm[_X_PRE] = self._adata.obsm[self._pre_integrated_embedding_obsm_key]
            if self._spatial_key is not None:
                self._emb_adatas[emb_key].obsm[_SPATIAL] = np.asarray(self._adata.obsm[self._spatial_key])
                if self._spatial_sample_key is not None:
                    self._emb_adatas[emb_key].obs[_SPATIAL_SAMPLE] = np.asarray(
                        self._adata.obs[self._spatial_sample_key].values
                    )
                if self._spatial_neighbor_key is not None:
                    self._emb_adatas[emb_key].obsm[_SPATIAL_NEIGHBORS] = np.asarray(
                        self._adata.obsm[self._spatial_neighbor_key]
                    )
                # Store pre-integrated embedding as niche feature proxy for
                # spatial_niche_knn_overlap; set after PCA so the key exists.
                self._emb_adatas[emb_key].obsm[_X_EXPR] = np.asarray(
                    self._adata.obsm[self._pre_integrated_embedding_obsm_key]
                )

        # Compute neighbors.  Only bio-conservation and batch-correction metrics
        # use these graphs; spatial metrics build their own, so a spatial-only
        # benchmark skips this step.
        needs_neighbors = self._bio_conservation_metrics is not None or self._batch_correction_metrics is not None
        if self._compute_neighbors and needs_neighbors:
            progress = self._emb_adatas.values()
            if self._progress_bar:
                progress = tqdm(progress, desc="Computing neighbors")

            k = min(max(self._neighbor_values), self._adata.n_obs - 1)
            for ad in progress:
                if neighbor_computer is not None:
                    neigh_result = neighbor_computer(ad.X, k)
                else:
                    neigh_result = pynndescent(ad.X, n_neighbors=k, random_state=0, n_jobs=self._n_jobs)
                for n in self._neighbor_values:
                    ad.uns[f"{n}_neighbor_res"] = neigh_result.subset_neighbors(n=min(n, k))
        elif not self._compute_neighbors:
            warnings.warn(
                "Computing Neighbors Skipped",
                UserWarning,
            )

        if self._region_key is not None and needs_neighbors:
            self._prepare_region_adatas(neighbor_computer)

        self._prepared = True

    def _prepare_region_adatas(
        self,
        neighbor_computer: Callable[[np.ndarray, int], NeighborsResults] | None = None,
    ) -> None:
        """Build per-label-value AnnData subsets with ``region_key`` as the label.

        For each unique value in ``label_key`` we subset the data, swap
        ``_LABELS`` for the region column, and pre-compute neighbor graphs so
        that the full bio/batch metric suite can run on each subset.

        Subsets with fewer than ``max(neighbor_values) + 1`` cells are skipped.
        """
        min_cells = max(self._neighbor_values) + 1
        self._region_emb_adatas = {ek: {} for ek in self._embedding_obsm_keys}

        label_vals = sorted(self._adata.obs[self._label_key].unique())
        progress = label_vals
        if self._progress_bar:
            progress = tqdm(label_vals, desc="Region subsets")

        for label_val in progress:
            mask = (self._adata.obs[self._label_key] == label_val).values
            n_cells = int(mask.sum())
            if n_cells < min_cells:
                warnings.warn(
                    f"Skipping region scoring for label '{label_val}': only {n_cells} cells (need >= {min_cells}).",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            sub = self._adata[mask]
            k = min(max(self._neighbor_values), n_cells - 1)

            for emb_key in self._embedding_obsm_keys:
                ad = AnnData(np.asarray(sub.obsm[emb_key]), obs=sub.obs.copy())
                ad.obs[_BATCH] = np.asarray(sub.obs[self._batch_key].values)
                ad.obs[_LABELS] = np.asarray(sub.obs[self._region_key].values)
                ad.obsm[_X_PRE] = np.asarray(sub.obsm[self._pre_integrated_embedding_obsm_key])
                if self._spatial_key is not None:
                    ad.obsm[_SPATIAL] = np.asarray(sub.obsm[self._spatial_key])
                    ad.obsm[_X_EXPR] = np.asarray(sub.obsm[self._pre_integrated_embedding_obsm_key])

                if neighbor_computer is not None:
                    neigh_result = neighbor_computer(ad.X, k)
                else:
                    neigh_result = pynndescent(ad.X, n_neighbors=k, random_state=0, n_jobs=self._n_jobs)
                for n in self._neighbor_values:
                    ad.uns[f"{n}_neighbor_res"] = neigh_result.subset_neighbors(n=min(n, k))

                self._region_emb_adatas[emb_key][label_val] = ad

    def _benchmark_region(self) -> None:
        """Run bio/batch metrics per label-value subset (region as label), then average."""
        region_metric_dict = {
            k: v for k, v in self._metric_collection_dict.items() if k in ("Bio conservation", "Batch correction")
        }
        if not region_metric_dict or not self._region_emb_adatas:
            return

        # metric_name → metric_type (handles nmi/ari split keys too)
        metric_to_type: dict[str, str] = {}
        for mt, mc in region_metric_dict.items():
            for mn in asdict(mc):
                metric_to_type[mn] = mt
                metric_to_type[f"{mn}_nmi"] = mt
                metric_to_type[f"{mn}_ari"] = mt

        # scores[emb_key][metric_name] = [score_label1, score_label2, ...]
        scores: dict[str, dict[str, list[float]]] = {ek: {} for ek in self._embedding_obsm_keys}

        for emb_key, label_adatas in self._region_emb_adatas.items():
            for label_val, ad in label_adatas.items():
                for _metric_type, metric_collection in region_metric_dict.items():
                    for metric_name, use_metric_or_kwargs in asdict(metric_collection).items():
                        if not use_metric_or_kwargs:
                            continue
                        try:
                            metric_fn = getattr(scib_metrics, metric_name)
                            if isinstance(use_metric_or_kwargs, dict):
                                metric_fn = partial(metric_fn, **use_metric_or_kwargs)
                            metric_value = getattr(MetricAnnDataAPI, metric_name)(ad, metric_fn)
                        except (ValueError, KeyError, RuntimeError, AttributeError) as exc:
                            warnings.warn(
                                f"Region metric '{metric_name}' failed for label '{label_val}' "
                                f"(emb '{emb_key}'): {exc}",
                                UserWarning,
                                stacklevel=2,
                            )
                            continue

                        if isinstance(metric_value, dict):
                            for k, v in metric_value.items():
                                scores[emb_key].setdefault(f"{metric_name}_{k}", []).append(float(v))
                        else:
                            scores[emb_key].setdefault(metric_name, []).append(float(metric_value))

        self._region_avg = {
            ek: {mn: float(np.nanmean(vals)) for mn, vals in m.items() if vals} for ek, m in scores.items()
        }

    def benchmark(self) -> None:
        """Run the pipeline."""
        if self._benchmarked:
            warnings.warn(
                "The benchmark has already been run. Running it again will overwrite the previous results.",
                UserWarning,
            )

        if not self._prepared:
            self.prepare()

        num_metrics = sum(
            [sum([v is not False for v in asdict(met_col)]) for met_col in self._metric_collection_dict.values()]
        )

        progress_embs = self._emb_adatas.items()
        if self._progress_bar:
            progress_embs = tqdm(self._emb_adatas.items(), desc="Embeddings", position=0, colour="green")

        for emb_key, ad in progress_embs:
            pbar = None
            if self._progress_bar:
                pbar = tqdm(total=num_metrics, desc="Metrics", position=1, leave=False, colour="blue")
            for metric_type, metric_collection in self._metric_collection_dict.items():
                for metric_name, use_metric_or_kwargs in asdict(metric_collection).items():
                    gc.collect()
                    if use_metric_or_kwargs:
                        pbar.set_postfix_str(f"{metric_type}: {metric_name}") if pbar is not None else None
                        metric_fn = getattr(scib_metrics, metric_name)
                        if isinstance(use_metric_or_kwargs, dict):
                            # Kwargs in this case
                            metric_fn = partial(metric_fn, **use_metric_or_kwargs)
                        metric_value = getattr(MetricAnnDataAPI, metric_name)(ad, metric_fn)
                        # nmi/ari metrics return a dict
                        if isinstance(metric_value, dict):
                            for k, v in metric_value.items():
                                self._results.loc[f"{metric_name}_{k}", emb_key] = v
                                self._results.loc[f"{metric_name}_{k}", _METRIC_TYPE] = metric_type
                        else:
                            self._results.loc[metric_name, emb_key] = metric_value
                            self._results.loc[metric_name, _METRIC_TYPE] = metric_type
                        pbar.update(1) if pbar is not None else None

        if self._region_key:
            self._benchmark_region()

        self._benchmarked = True

    def get_results(self, min_max_scale: bool = False, clean_names: bool = True) -> pd.DataFrame:
        """Return the benchmarking results.

        Parameters
        ----------
        min_max_scale
            Whether to min max scale the results.
        clean_names
            Whether to clean the metric names.

        Returns
        -------
        The benchmarking results.
        """
        df = self._results.transpose()
        df.index.name = "Embedding"
        df = df.loc[df.index != _METRIC_TYPE]
        if min_max_scale:
            # Use sklearn to min max scale
            df = pd.DataFrame(
                MinMaxScaler().fit_transform(df),
                columns=df.columns,
                index=df.index,
            )
        if clean_names:
            df = df.rename(columns=metric_name_cleaner)
        df = df.transpose()
        df[_METRIC_TYPE] = self._results[_METRIC_TYPE].values

        # Compute per-category aggregate scores
        per_class_score = df.groupby(_METRIC_TYPE).mean().transpose()

        # Add region-aware aggregate columns when region_key was used
        if self._region_key and self._region_avg:
            # Build metric_name → metric_type map (including nmi/ari split keys)
            _metric_to_type: dict[str, str] = {}
            for _mt, _mc in self._metric_collection_dict.items():
                if _mt in ("Bio conservation", "Batch correction"):
                    for _mn in asdict(_mc):
                        _metric_to_type[_mn] = _mt
                        _metric_to_type[f"{_mn}_nmi"] = _mt
                        _metric_to_type[f"{_mn}_ari"] = _mt

            for emb_key in self._embedding_obsm_keys:
                ravg = self._region_avg.get(emb_key, {})
                _type_vals: dict[str, list[float]] = {}
                for mn, v in ravg.items():
                    col = f"Region {_metric_to_type[mn]}" if mn in _metric_to_type else None
                    if col:
                        _type_vals.setdefault(col, []).append(v)
                for col, vals in _type_vals.items():
                    per_class_score.loc[emb_key, col] = float(np.mean(vals))

        # Build Total score.  Weights follow the original scIB manuscript
        # (0.4 batch + 0.6 bio).  Spatial axes are averaged across all enabled
        # spatial groups and enter a normalised weighted average with weight
        # spatial_conservation_weight (default 0.0, so they do not affect Total
        # unless explicitly enabled).  Total stays on the [0, 1] scale.
        if self._batch_correction_metrics is not None and self._bio_conservation_metrics is not None:
            total = 0.4 * per_class_score["Batch correction"] + 0.6 * per_class_score["Bio conservation"]
            if self._spatial_conservation_weight > 0.0:
                _spatial_groups = [
                    g
                    for g in ("Coordinate preservation", "Niche preservation", "Domain boundary")
                    if g in per_class_score.columns
                ]
                if _spatial_groups:
                    spatial_mean = sum(per_class_score[g] for g in _spatial_groups) / len(_spatial_groups)
                    w = self._spatial_conservation_weight
                    total = (total + w * spatial_mean) / (1.0 + w)
            per_class_score["Total"] = total

        df = pd.concat([df.transpose(), per_class_score], axis=1)
        df = df.astype(dict.fromkeys(per_class_score.columns, object))
        df.loc[_METRIC_TYPE, per_class_score.columns] = _AGGREGATE_SCORE
        # Region aggregate columns get their own group header in the plot
        _region_agg_cols = [c for c in per_class_score.columns if str(c).startswith("Region ")]
        if _region_agg_cols:
            df.loc[_METRIC_TYPE, _region_agg_cols] = _REGION_SCORE
        return df

    def plot_results_table(self, min_max_scale: bool = False, show: bool = True, save_dir: str | None = None) -> Table:
        """Plot the benchmarking results.

        Parameters
        ----------
        min_max_scale
            Whether to min max scale the results.
        show
            Whether to show the plot.
        save_dir
            The directory to save the plot to. If `None`, the plot is not saved.
        """

        def _fmt(x: float) -> str:
            """Format to 2 d.p., mapping -0.00 → 0.00."""
            v = round(float(x), 2)
            return "0.00" if v == 0.0 else f"{v:.2f}"

        num_embeds = len(self._embedding_obsm_keys)
        cmap_fn = lambda col_data: normed_cmap(col_data, cmap=mpl.cm.PRGn, num_stds=2.5)
        df = self.get_results(min_max_scale=min_max_scale)
        # Do not want to plot what kind of metric it is
        plot_df = df.drop(_METRIC_TYPE, axis=0)
        # Sort by total score
        if self._batch_correction_metrics is not None and self._bio_conservation_metrics is not None:
            sort_col = "Total"
        elif self._batch_correction_metrics is not None:
            sort_col = "Batch correction"
        elif self._bio_conservation_metrics is not None:
            sort_col = "Bio conservation"
        else:
            # Only spatial conservation — no sensible ranking across embeddings
            sort_col = plot_df.columns[0]
        plot_df = plot_df.sort_values(by=sort_col, ascending=False).astype(np.float64)
        plot_df["Method"] = plot_df.index

        # Split columns by metric type, using df as it doesn't have the new method col
        # Both aggregate and region-conservation columns are shown as bar charts
        _bar_types = {_AGGREGATE_SCORE, _REGION_SCORE}
        score_cols = df.columns[df.loc[_METRIC_TYPE].isin(_bar_types)]
        other_cols = df.columns[~df.loc[_METRIC_TYPE].isin(_bar_types)]
        column_definitions = [
            ColumnDefinition("Method", width=1.5, textprops={"ha": "left", "weight": "bold"}),
        ]
        # Circles for the metric values
        column_definitions += [
            ColumnDefinition(
                col,
                title=col.replace(" ", "\n", 1),
                width=1.5,
                textprops={
                    "ha": "center",
                    "bbox": {"boxstyle": "circle", "pad": 0.25},
                },
                cmap=cmap_fn(plot_df[col]),
                group=df.loc[_METRIC_TYPE, col],
                formatter=_fmt,
            )
            for i, col in enumerate(other_cols)
        ]
        # Bars for the aggregate scores
        column_definitions += [
            ColumnDefinition(
                col,
                width=1.5,
                title=col.replace(" ", "\n", 1),
                plot_fn=bar,
                plot_kw={
                    "cmap": mpl.cm.YlGnBu,
                    "plot_bg_bar": False,
                    "annotate": True,
                    "height": 0.9,
                    "formatter": _fmt,
                },
                group=df.loc[_METRIC_TYPE, col],
                border="left" if i == 0 else None,
            )
            for i, col in enumerate(score_cols)
        ]
        # Allow to manipulate text post-hoc (in illustrator)
        with mpl.rc_context({"svg.fonttype": "none"}):
            fig, ax = plt.subplots(figsize=(len(df.columns) * 1.25, 3 + 0.3 * num_embeds))
            tab = Table(
                plot_df,
                cell_kw={
                    "linewidth": 0,
                    "edgecolor": "k",
                },
                column_definitions=column_definitions,
                ax=ax,
                row_dividers=True,
                footer_divider=True,
                textprops={"fontsize": 10, "ha": "center"},
                row_divider_kw={"linewidth": 1, "linestyle": (0, (1, 5))},
                col_label_divider_kw={"linewidth": 1, "linestyle": "-"},
                column_border_kw={"linewidth": 1, "linestyle": "-"},
                index_col="Method",
            ).autoset_fontcolors(colnames=plot_df.columns)
            # `autoset_fontcolors` only recolors cells that expose a `.text` attribute. The
            # aggregate score columns are drawn with `plot_fn=bar`, whose value label is a raw
            # `ax.text` call inside an inset axes, so those cells are silently skipped and the
            # label stays black even on the near-black end of the colormap. Recolor them here
            # using the same colormap and value the bar itself was drawn with.
            for col in score_cols:
                for cell in tab.get_column(col).cells:
                    text_color = contrasting_font_color(mpl.cm.YlGnBu(float(cell.content)))
                    for text in cell.axes_inset.texts:
                        text.set_color(text_color)
        if show:
            plt.show()
        if save_dir is not None:
            fig.savefig(os.path.join(save_dir, "scib_results.svg"), facecolor=ax.get_facecolor(), dpi=300)

        return tab
