# Entry Points & Workflows

STEP follows the [`AnnData`](https://anndata.readthedocs.io/en/latest/) and [`Scanpy`](https://scanpy.readthedocs.io/en/stable/) ecosystem to take raw spatial transcriptomics (SRT) counts and spatial coordinates directly into **dual embeddings**, **spatial coherence**, **Spatial MicroArchitectures (MAs)**, and **multi-section spatial domains**.
As a result, minimal preprocessing is required beyond gene selection and basic cell filtering.
Full class signatures are available in the [API reference](https://sggb0nd.github.io/step/autoapi/index.html#api-reference).

## 1. Dual Embeddings & Spatial Domains (`step.stModel`)

`step.stModel` learns batch-aligned spatial representations across one or multiple SRT sections—**without requiring sections to be contiguous**. Pass section identifiers via `batch_key` in `adata.obs`.

Key spatial-graph parameters:
1. `coord_keys`: keys in `adata.obs` storing spatial coordinates (default `('array_row', 'array_col')` for Visium grids; e.g. `('x', 'y')` for imaging-based SRT).
2. `edge_clip`: grid cut-off distance for spot arrays (`2` for Visium, `1` for Visium HD / Stereo-seq bins, or `None` for kNN graphs on single-cell SRT).
3. `max_neighs`: maximum kNN neighbors per cell when constructing Euclidean spatial graphs for single-cell resolution SRT (MERFISH, STARmap PLUS, Slide-seq V2).

Setting `e2e=False` runs STEP's 2-stage training mode so both the **cell-intrinsic embedding** (`adata.obsm['X_unsmoothed']`) and the **spatially aggregated embedding** (`adata.obsm['X_smoothed']`) are produced for downstream spatial coherence and MicroArchitecture discovery. (For fast spatial-domain-only runs, set `e2e=True`.)

### Dual embedding generation & spatial coherence

```python
import numpy as np
from step import stModel

stepc = stModel(
    adata,
    n_top_genes=2000,
    batch_key='library_id',      # None for single-section data
    coord_keys=('x', 'y'),
    geneset_to_use=None,         # or predefined gene panel
    edge_clip=None,              # kNN spatial graph for single-cell SRT
    max_neighs=30,
)

# 2-stage mode produces both X_unsmoothed (intrinsic) and X_smoothed (spatial)
stepc.run(
    e2e=False,
    epochs=400,
    n_iterations=2000,
    n_samples=2048,
    graph_batch_size=2,
)

adata = stepc.adata

# Per-cell spatial coherence = cosine similarity between intrinsic & spatial embeddings
u = adata.obsm['X_unsmoothed']
s = adata.obsm['X_smoothed']
adata.obs['cosine'] = np.sum(u * s, axis=1) / (
    np.linalg.norm(u, axis=1) * np.linalg.norm(s, axis=1) + 1e-12
)
```

### Spatial domain & sub-domain identification

```python
stepc.cluster(n_clusters=10)
stepc.sub_cluster(n_clusters=3, pre_key='domain')

# Visualize spatial domains or spatial coherence across sections
stepc.spatial_plot(
    color=['domain', 'cosine'],
    with_images=False,
)

# Save model configuration, weights, and AnnData outputs
stepc.save('stmodel_config')
```

## 2. Spatial MicroArchitecture Discovery (`step.models.niche.MicroArc`)

`MicroArc` (also exported as `NicheAnalysis`) discovers recurring **Spatial MicroArchitectures (MAs)** directly from STEP's per-cell spatial coherence scores:

1. **Low-coherence focal anchors**: selects cells with `coherence_col < coherence_threshold` (cells whose transcriptional identity diverges from their surrounding tissue neighborhood, marking interfaces and structured niches).
2. **Local cell-type neighborhood graphs**: constructs a radius-bounded spatial graph (`radius`, `edge_threshold`) around each focal anchor with node cell-type labels (`label_col`).
3. **Weisfeiler-Lehman (WL) graph kernels & spectral clustering**: computes pairwise WL subtree kernel similarity across all local graphs (`compute_kernel_matrix` / `compute_kernel_and_cluster`, with `"full"` or Nyström `"approx"` spectral clustering) to group recurring tissue microarchitectures across sections or conditions.

### Building graphs, clustering MAs, and summarizing patterns

```python
from step.models.niche import MicroArc

niche = MicroArc(
    metadata=metadata,            # DataFrame with spatial cols, cell types, batch, and 'cosine'
    label_col='cell_type',
    batch_col='library_id',
    spatial_cols=('x', 'y'),
    coherence_col='cosine',
    coherence_threshold=0.4,
    radius=100,                   # physical units matching spatial_cols (e.g., microns)
    edge_threshold=50,            # defaults to radius / 2
    n_clusters=5,
    n_iter=5,                     # Weisfeiler-Lehman iterations
)

# 1. Build local cell-type neighborhood graphs around low-coherence anchors
query_cells = metadata.index
niche.create_graphs(query_cells)

# 2. Compute WL graph kernel matrix and cluster into MicroArchitectures
# Use method='approx' (Nyström) for large cohorts with >10k graphs
niche.compute_kernel_and_cluster(method='full', save_kernel_matrix=True)

# 3. Quantify per-MA counts, section proportions, and conserved vs. condition-specific patterns
cluster_stats = niche.analyze_patterns(
    enrichment_threshold=2.0,
    specificity_threshold=0.8,
)

# 4. Visualize canonical average MA graphs and spatial MA distributions
niche.plot_patterns(cluster_stats)
niche.plot_spatial_pattern_distribution(
    metadata=metadata,
    background_cells=metadata.index,
)
```

To reload a saved MA annotation directly from a metadata table without re-clustering:

```python
niche = MicroArc.restore_from_metadata(
    metadata=metadata,
    center_pattern_key='ma_cluster',
    label_col='cell_type',
    batch_col='library_id',
    spatial_cols=('x', 'y'),
    coherence_col='cosine',
    radius=100,
)
```

See the five **Spatial MicroArchitecture Tutorials** (CRC Visium HD, Prostate Slide-seq V2, MERFISH Mouse Hypothalamus, STARmap PLUS Mouse CNS, and Cross-Platform MERFISH -> STARmap PLUS) for complete end-to-end analyses including WL cross-section/cross-platform transfer, null-calibrated specificity controls, LIANA+ ligand-receptor communication, panel-aware pathway enrichment, and same-cell-type coherence reprogramming.

## 3. Reference-Guided Spot Deconvolution (`step.crossModel`)

For multicellular-resolution SRT spots (such as 10x Visium), `step.crossModel` co-embeds a labeled single-cell reference (`sc_adata`) with SRT spots (`st_adata`) to infer domain-aware cell-type compositions per spot.

```python
from step import crossModel

stepc = crossModel(
    sc_adata=ref_adata,
    st_adata=st_adata,
    n_top_genes=2000,
    batch_key='batch',
    class_key='celltype',
    st_batch_key='library_id',
)

stepc.integrate(
    epochs=400,
    batch_size=1024,
    split_rate=0.2,
    need_anchors=False,
)

stepc.generate_domains(
    use_st_decoder=False,
    epochs=800,
    batch_size=1024,
    smooth_epochs=800,
)

stepc.deconv(
    epochs=1500,
    domain_key='domain',
    cell_type_key='celltype',
)

celltypes = stepc.st_adata.obsm['deconv'].columns
stepc.st_adata.obs[celltypes] = stepc.st_adata.obsm['deconv']
stepc.spatial_plot(color=list(celltypes[:4]), library_id='A')
```
