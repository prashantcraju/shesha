[![PyPI version](https://img.shields.io/pypi/v/shesha-geometry.svg?cache=bust)](https://pypi.org/project/shesha-geometry/)
[![Tests](https://github.com/prashantcraju/shesha/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/prashantcraju/shesha/actions/workflows/test.yml)
[![Documentation Status](https://readthedocs.org/projects/shesha-geometry/badge/?version=latest)](https://shesha-geometry.readthedocs.io/en/latest/?badge=latest)
[![CodeFactor](https://www.codefactor.io/repository/github/prashantcraju/shesha/badge)](https://www.codefactor.io/repository/github/prashantcraju/shesha)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18227453.svg)](https://doi.org/10.5281/zenodo.18227453)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/prashantcraju/shesha/blob/main/LICENSE)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/shesha-geometry?period=total&units=NONE&left_color=GRAY&right_color=BLUE&left_text=downloads)](https://pepy.tech/projects/shesha-geometry)
<p align="center">
    <img src="https://i.imgur.com/oJ5YhBo.jpg" alt="Shesha Logo" width="300">
</p>

# Shesha

**Pronunciation:** SHAY-shuh (/ˈʃeɪʃə/)

Geometric analysis of high-dimensional representations: stability, similarity, and dimensionality.

Shesha is a Python toolkit for characterizing the geometry of high-dimensional representations. At its core, it measures *geometric stability* by quantifying the self-consistency of a representation's pairwise distance structure (RDMs) under controlled internal perturbations.

Alongside its stability metrics, Shesha includes:

- **Representational similarity:** compare representations using RSA, CKA, and Procrustes disparity.
- **Effective dimensionality:** estimate how many dimensions a representation effectively uses with the participation ratio.
- **Geometry profiles:** characterize the spectral structure of a representation.
- **Diagnostic reports:** run multiple methods together and collect the results in a single report.
- **Biological data:** apply geometric analysis to biological datasets with `shesha.bio`, including `AnnData` support.

**[Full documentation at shesha-geometry.readthedocs.io](https://shesha-geometry.readthedocs.io/en/latest/)**

## Installation

```bash
pip install shesha-geometry
```

All core metrics (including supervised metrics such as `lda_stability`) run on the core dependencies (`numpy`, `scipy`, `pandas`) alone and do not require `scikit-learn`.

For single-cell biology workflows (`shesha.bio`), install with the `bio` extra, which adds `anndata` (for `AnnData` wrappers) and `scikit-learn` (for k-NN perturbation coherence, `method="knn"`):

```bash
pip install "shesha-geometry[bio]"
```

For LOESS residuals in `shesha.bio.discordance(..., method="loess")`, install the `loess` extra (`statsmodels`):

```bash
pip install "shesha-geometry[loess]"
```

## Quick Start

```python
import numpy as np
import shesha

X = np.random.randn(500, 768)  # (n_samples, n_features)

stability = shesha.feature_split(X, n_splits=30, seed=320)
print(f"Feature-split stability: {stability:.3f}")
```

For the full API reference, installation guide, and usage examples, see the [documentation](https://shesha-geometry.readthedocs.io/en/latest/).

## Known limitations
- `sample_split` and `anchor_stability` correlate unmatched distance entries and are deprecated. Their outputs must not be used for scientific inference. Use `replicate_stability` and `anchor_profile_stability` with matched replicates instead.
- Data intervals are calibrated only to first order. Use `return_type="result"`: its intervals never repeat observations. The legacy dictionary returned by `n_bootstrap_ci` alone resamples with replacement and sits too high for similarity metrics. Estimators whose bias shrinks slower than 1/n (for example Procrustes with many features per observation) can still undercover. Check with `shesha.subsample_convergence`. See [Sources of uncertainty](https://shesha-geometry.readthedocs.io/en/latest/guide/uncertainty.html).

## Tutorials

Explore `shesha` with these interactive notebooks (most take < 5 minutes; the vision tutorial is longer because it loads several pretrained models):

* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prashantcraju/shesha/blob/main/tutorials/llm_embeddings_tutorial.ipynb) **LLM Embeddings** - Analyze embedding stability across layers and models using `feature_split`.
* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prashantcraju/shesha/blob/main/tutorials/spectral_profile_tutorial.ipynb) **Spectral & Rotation Profiles** - Diagnose effective dimensionality, basis alignment, and permutation nulls with `spectral_profile`, `rotation_profile`, and `feature_permutation_null`.
* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prashantcraju/shesha/blob/main/tutorials/steering_vectors_tutorial.ipynb) **Steering Vectors** - Compute steering vectors from contrastive pairs and measure their consistency.
* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prashantcraju/shesha/blob/main/tutorials/vision_models_tutorial.ipynb) **Vision Models** - Compare geometric stability across ResNets, ViTs, and other architectures.
* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prashantcraju/shesha/blob/main/tutorials/drift_tutorial.ipynb) **Representational Drift** - Measure drift from Gaussian noise injection and LoRA fine-tuning.
* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prashantcraju/shesha/blob/main/tutorials/training_drift_tutorial.ipynb) **Training Dynamics** - Track geometric stability during training to detect representation collapse.
* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prashantcraju/shesha/blob/main/tutorials/crispr_tutorial.ipynb) **CRISPR (Bio)** - Use `shesha.bio` to analyze coherence in single-cell CRISPR perturbation experiments.

## Citation

If you use `shesha-geometry`, please cite:
```bibtex
@software{shesha2026,
  title = {Shesha: Self-Consistency Metrics for Representational Stability},
  author = {Raju, Prashant C.},
  year = {2026},
  howpublished = {Zenodo},
  doi = {10.5281/zenodo.18227453},
  url = {https://doi.org/10.5281/zenodo.18227453},
  copyright = {MIT License}
}

@article{raju2026geometric,
  title = {Geometric Stability: The Missing Axis of Representations},
  author = {Raju, Prashant C.},
  journal = {arXiv preprint arXiv:2601.09173},
  year = {2026}
}
```

If you use the supervised variants (`supervised_alignment`, `lda_stability`, `variance_ratio`, `class_separation_ratio`), please also cite:
```bibtex
@inproceedings{raju2026canary,
  title = {The Geometric Canary: Predicting Steerability and Detecting Drift via Representational Stability},
  author = {Raju, Prashant C.},
  booktitle = {ICML Mechanistic Interpretability Workshop},
  year= {2026}
}
```

If you use the `shesha.bio` module, please also cite:
```bibtex
@article{raju2026crispr,
  title = {Directional coherence and effect magnitude in single-cell {CRISPR} perturbation responses},
  author = {Raju, Prashant C.},
  journal = {arXiv preprint arXiv:2604.16642},
  year = {2026}
}
```

If you use `sim.cka`, `sim.cka_linear`, `sim.cka_debiased`, `compute_rdm`, `rdm_similarity`, `rdm_drift`, `sim.rdm_similarity`, `participation_ratio`, `spectral_profile`, `rotation_profile`, or `feature_permutation_null`, please also cite the original authors. BibTeX is in the [citation guide](https://shesha-geometry.readthedocs.io/en/latest/citation.html).

## License

MIT

---

<sub>Logo generated by [Nano Banana Pro](https://nanobananapro.com)</sub>
