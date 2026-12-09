# Results Storage

## Dual Embedding & Spatial Coherence Outputs

1. **Cell-intrinsic (unsmoothed) embedding**: stored in `adata.obsm['X_unsmoothed']` when running `stModel.run(e2e=False)` (2-stage mode).
2. **Spatially aggregated (smoothed) embedding**: stored in `adata.obsm['X_smoothed']` for `stModel` and `crossModel`.
3. **Per-cell spatial coherence**: computed as the cosine similarity between `adata.obsm['X_unsmoothed']` and `adata.obsm['X_smoothed']`, conventionally stored in `adata.obs['cosine']` (matching `MicroArc(coherence_col='cosine')`).

## Spatial MicroArchitecture (`MicroArc`) Outputs

After running `niche.create_graphs(...)` and `niche.compute_kernel_and_cluster(...)` on a `step.models.niche.MicroArc` instance:

1. `niche.graphs`: list of local `networkx.Graph` cell-type neighborhood graphs built around low-coherence focal anchors.
2. `niche.center_indices`: cell/spot indices of the focal anchors corresponding to each graph in `niche.graphs`.
3. `niche.neighbor_indices`: list of neighbor index sets belonging to each local graph.
4. `niche.clusters`: assigned MicroArchitecture (MA) cluster IDs for every focal anchor in `niche.center_indices`.
5. `niche.kernel_matrix`: pairwise Weisfeiler-Lehman (WL) graph-kernel similarity matrix (populated when `save_kernel_matrix=True` or returned by `niche.compute_kernel_matrix()`).
6. `niche.analyze_patterns(...)`: returns a summary `pandas.DataFrame` containing per-MA graph counts, per-section proportions, and pattern classifications (conserved vs. section/condition-enriched).

## Spatial Domain Identification Outputs

1. Spatial domain assignments are stored in `adata.obs['domain']` for `stModel` and `crossModel`.
2. Spatial sub-domain assignments are stored in `adata.obs['sub_domain']` for `stModel` and `crossModel`.

## Reference-Guided Deconvolution & Imputation Outputs

1. Normalized (sum-to-1) spot deconvolution proportions are stored in `adata.obsm['deconv']` for `crossModel`.
2. Unnormalized deconvolution abundances are stored in `adata.obs['deconv_abundance']` for `crossModel`.
3. Co-embedded representations are stored in `adata.obsm['X_rep']` (and `adata.obsm['X_anchord']` when annotation anchoring is enabled).
4. Batch-corrected and imputed gene expression profiles are stored in `adata.layers['corrected_counts']` and `adata.layers['imputed_counts']`.

## Saving and Loading Artifacts

- **STEP models (`stModel`, `crossModel`)**: call `.save(dir_path)` to export the `AnnData` object, model weights (`model.pth`), and configuration (`config.json`), and `.load(dir_path)` to restore them.
- **MicroArchitecture models (`MicroArc`)**: persist focal anchor MA labels back into `metadata` (e.g., `metadata.loc[niche.center_indices, 'ma_cluster'] = niche.clusters`) and reload anytime with `MicroArc.restore_from_metadata(metadata, center_pattern_key='ma_cluster', ...)`.
