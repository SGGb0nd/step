.. STEP documentation master file, created by
   sphinx-quickstart on Thu Jan 11 17:09:12 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to STEP's documentation!
================================

.. image:: _static/images/STEP_fig_1a.webp
   :alt: STEP Spatial MicroArchitecture workflow overview
   :align: center

Overview
--------
**STEP** (*Spatial Transcriptomics Embedding Procedure*) is a deep learning framework for discovering **Spatially Structured MicroArchitectures (MAs)**, quantifying **per-cell spatial coherence**, and identifying **multi-section spatial domains** across spatially resolved transcriptomics (SRT) platforms.

STEP disentangles three core sources of variation in SRT data—**Transcriptional Variations**, **Batch Variations**, and **Spatial Variations**—through three coordinated modules:

- **Backbone model**: a Transformer-based gene-module encoder learning batch-invariant **cell-intrinsic embeddings** (``X_unsmoothed``).
- **Batch-effect model**: a pair of inverse batch-embedding transformations for decoupled cross-section and cross-sample batch alignment.
- **Spatial model**: a GCN-based spatial filter/smoother operating directly on the backbone embedding to produce **spatially aggregated embeddings** (``X_smoothed``).

Comparing each cell's **intrinsic embedding** against its **spatially aggregated embedding** yields a continuous **spatial coherence** score. Low-coherence cells pinpoint local tissue interfaces and heterogeneous cellular niches; constructing local cell-type neighborhood graphs around these focal anchors and clustering them with **Weisfeiler-Lehman (WL) graph kernels** reveals recurring **Spatial MicroArchitectures (MAs)** that generalize across biological replicates, tissue sections, and spatial transcriptomics technologies (Visium HD, Slide-seq V2, MERFISH, STARmap PLUS, Stereo-seq, and Visium).

.. image:: _static/images/STEP_fig_1b.webp
   :alt: STEP model architecture
   :align: center

Contents:
---------
.. toctree::
   :maxdepth: 3
.. * :ref:`genindex`
.. * :ref:`modindex`
.. * :ref:`search`
