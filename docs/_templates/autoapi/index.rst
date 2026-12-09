Installation
============

.. code-block:: bash

   pip install step-kit

Then install DGL for your specific environment. For example, to install DGL 1.1.3 with CUDA 11.7, run:

.. code-block:: bash

   pip install dgl==1.1.3 -f https://data.dgl.ai/wheels/cu117/repo.html

The official DGL installation guide can be found `here <https://docs.dgl.ai/install/index.html>`_.


Usage
=====

.. toctree::
   :titlesonly:
   :maxdepth: 1

   ../../usages/entries.md
   ../../usages/results.md


Spatial MicroArchitecture Tutorials
===================================

End-to-end executed tutorials demonstrating STEP's flagship workflow: dual cell-intrinsic and spatially aggregated embeddings, per-cell spatial coherence, Weisfeiler-Lehman (WL) graph-kernel MicroArchitecture (MA) discovery, cross-section and cross-platform MA transfer, ligand-receptor communication, pathway enrichment, and coherence-dependent transcriptional reprogramming.

.. toctree::
   :titlesonly:
   :maxdepth: 1

   ../../notebooks/crc_visium_hd_microarchitecture
   ../../notebooks/prostate_slideseq_v2_microarchitecture
   ../../notebooks/brain_merfish_hypothalamus_microarchitecture
   ../../notebooks/brain_starmap_plus_microarchitecture
   ../../notebooks/brain_cross_platform_merfish_starmap_microarchitecture


Spatial Domains & Representation Tutorials
==========================================

Supporting tutorials for multi-section spatial representation learning, spatial domain identification, and cross-resolution tissue mapping across Visium, Visium HD, Slide-seq V2, and MERFISH.

.. toctree::
   :titlesonly:
   :maxdepth: 1

   ../../notebooks/crc_visium_hd_representation
   ../../notebooks/prostate_slideseq_v2_representation
   ../../notebooks/DLFPC
   ../../notebooks/MERFISH
   ../../notebooks/human_colorectal_cancer
   ../../notebooks/mouse_small_intestine
   ../../notebooks/Human_Lymph_Node


API Reference
=============

This page contains auto-generated API reference documentation.

.. toctree::
   :titlesonly:

   {% for page in pages %}
   {% if page.top_level_object and page.display %}
   {{ page.include_path }}
   {% endif %}
   {% endfor %}
