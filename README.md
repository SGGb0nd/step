# STEP: Spatial Transcriptomics Embedding Procedure
[![Docs](https://github.com/SGGb0nd/step/actions/workflows/mkdocs.yaml/badge.svg)](https://github.com/SGGb0nd/step/actions/workflows/mkdocs.yaml)
[![Pages](https://github.com/SGGb0nd/step/actions/workflows/pages/pages-build-deployment/badge.svg)](https://github.com/SGGb0nd/step/actions/workflows/pages/pages-build-deployment)
[![PyPI version](https://badge.fury.io/py/step-kit.svg)](https://badge.fury.io/py/step-kit)
[![DOI](https://img.shields.io/badge/DOI-10.1101/2024.04.15.589470-B31B1B.svg)](https://doi.org/10.1101/2024.04.15.589470)

![STEP workflow overview](docs/_static/images/STEP_fig_1a.webp)
![STEP model architecture](docs/_static/images/STEP_fig_1b.webp)

## Introduction
**STEP** (*Spatial Transcriptomics Embedding Procedure*) is a deep learning framework for discovering **Spatially Structured MicroArchitectures (MAs)**, quantifying **per-cell spatial coherence**, and identifying **multi-section spatial domains** in spatially resolved transcriptomics (SRT) data.

STEP captures three fundamental sources of variation in SRT data—**Transcriptional Variations**, **Batch Variations**, and **Spatial Variations**—through three coordinated modules:
- **Backbone model**: a Transformer-based gene-module encoder producing batch-invariant **cell-intrinsic embeddings**.
- **Batch-effect model**: a pair of inverse transformations utilizing *batch embeddings* for decoupled cross-section and cross-sample batch alignment.
- **Spatial model**: a GCN-based spatial filter/smoother operating directly on the backbone embedding to produce **spatially aggregated embeddings**.

By contrasting each cell's **intrinsic embedding** against its **spatially aggregated embedding**, STEP computes a continuous **spatial coherence** score. Low-coherence cells pinpoint local tissue interfaces and cellular niches; extracting local cell-type neighborhood graphs around these focal anchors and clustering them via **Weisfeiler-Lehman (WL) graph kernels** reveals recurring **Spatial MicroArchitectures (MAs)** across replicates, tissue conditions, and SRT technologies.

## Key Features

- **Spatial MicroArchitecture (MA) discovery (`step.models.niche.MicroArc`)**: Identifies recurring, spatially structured cellular niches from low-coherence focal anchors using Weisfeiler-Lehman graph kernels and spectral / Nyström clustering.
- **Cross-section & cross-platform MA transfer**: Transfers learned MAs across biological replicates, tissue sections, and distinct SRT technologies (e.g., MERFISH to STARmap PLUS) with null-calibrated specificity controls.
- **Coherence-dependent reprogramming & niche biology**: Enables downstream quantification of same-cell-type transcriptional reprogramming at low-coherence anchors, ligand-receptor communication (LIANA+), and pathway enrichment.
- **Multi-section spatial domain alignment (`step.stModel`)**: Aligns contiguous and non-contiguous SRT sections to identify conserved spatial domains and sub-domains without requiring coordinate registration.
- **Platform-agnostic scalability**: Scales across SRT resolutions and technologies including **Visium HD**, **Slide-seq V2**, **MERFISH**, **STARmap PLUS**, **Stereo-seq**, **Visium**, and **ST**.
- **High computational efficiency**: 4–8 GB GPU memory handles 100,000+ spatial locations in fast mode (<6 minutes for 2,000 iterations on an NVIDIA RTX 3090).

## Documentation & Spatial MicroArchitecture Tutorials

- **Documentation site**: [https://sggb0nd.github.io/step/](https://sggb0nd.github.io/step/)
- **Flagship Spatial MicroArchitecture (MA) tutorials**:
  - **Human CRC (Visium HD)**: tumor-periphery MA discovery and ligand-receptor signaling (`crc_visium_hd_microarchitecture.ipynb`)
  - **Human Prostate (Slide-seq V2)**: prostate MA discovery and cellular communication (`prostate_slideseq_v2_microarchitecture.ipynb`)
  - **Mouse Hypothalamus (MERFISH)**: multi-Bregma MA discovery, cross-animal reproducibility, sex-specific within-MA rewiring, and coherence reprogramming (`brain_merfish_hypothalamus_microarchitecture.ipynb`)
  - **Mouse Whole-Brain CNS (STARmap PLUS)**: whole-brain MA discovery, LIANA+ signaling, panel-aware GO/Reactome pathways, and coherence reprogramming (`brain_starmap_plus_microarchitecture.ipynb`)
  - **Cross-Technology Mouse Brain (MERFISH -> STARmap PLUS)**: WL graph-kernel MA transfer, null-calibrated specificity rejection control, and pathway concordance (`brain_cross_platform_merfish_starmap_microarchitecture.ipynb`)
- Executable [tutorial notebooks](https://github.com/SGGb0nd/STEP-analysis/tree/main/notebooks/tutorials) and supporting manuscript workflows live in the [STEP-analysis repository](https://github.com/SGGb0nd/STEP-analysis).

Clone STEP together with its submodules using:

```bash
git clone --recurse-submodules https://github.com/SGGb0nd/step.git
```

## System Requirements
- **Software Requirements**: Python 3.10+, CUDA 11.6+, PyTorch 1.13.1+, and DGL 1.1.3+.
- **Hardware Requirements**: NVIDIA GPU with CUDA support (recommended), 8 GB+ GPU memory.

## Installation

### Quick Installation (Recommended for Python 3.10, Linux, CUDA 11.7)

```bash
pip install step-kit[cu117]
```

This command installs STEP along with compatible versions of PyTorch and DGL.

### Basic Installation

```bash
pip install step-kit
```

⚠️ **Critical Note**:
- This basic installation **does not** include PyTorch and DGL.
- STEP **will not function** without PyTorch and DGL properly installed.
- You must install these dependencies separately before using STEP.

### Manual Dependency Installation

If you need to install specific versions of PyTorch and DGL:

1. Install DGL (example for latest DGL compatible with PyTorch 2.3.x and CUDA 11.8):
   ```bash
   pip install dgl -f https://data.dgl.ai/wheels/torch-2.3/cu118/repo.html
   ```

2. Install PyTorch (example for PyTorch 2.3.1 with CUDA 11.8):
   ```bash
   pip install torch==2.3.1+cu118 -f https://download.pytorch.org/whl/cu118/torch_stable.html
   ```

For more information on installing PyTorch and DGL, visit:
- PyTorch: https://pytorch.org/
- DGL: https://www.dgl.ai/

Remember to choose versions compatible with your system configuration and CUDA version (if applicable).

## Contribution

We welcome contributions! Please see [`CONTRIBUTING.md`](./CONTRIBUTING.md) for more details!

## License

step is licensed under [LICENSE](./LICENSE)

## Contact

If you have any questions, please feel free to contact us at [here](mailto:lilounan1997@gmail.com), or feel free to open an issue on this repository.

## Citation
The preprint of STEP is available at [bioRxiv](https://www.biorxiv.org/content/early/2024/04/20/2024.04.15.589470.full.pdf). If you use STEP in your research, please cite:

```bibtex
@article{Li2024.04.15.589470,
  title = {{{STEP}}: {{Spatial}} Transcriptomics Embedding Procedure for Multi-Scale Biological Heterogeneities Revelation in Multiple Samples},
  author = {Li, Lounan and Li, Zhong and Li, Yuanyuan and Yin, Xiao-ming and Xu, Xiaojiang},
  year = {2024},
  journal = {bioRxiv : the preprint server for biology},
  eprint = {https://www.biorxiv.org/content/early/2024/04/20/2024.04.15.589470.full.pdf},
  publisher = {Cold Spring Harbor Laboratory},
  doi = {10.1101/2024.04.15.589470},
}
```
