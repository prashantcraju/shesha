Installation
============

Requirements
------------

- Python 3.9 or later
- ``numpy >= 1.20``
- ``scipy >= 1.7``
- ``pandas >= 1.3``

All core metrics in ``shesha.core`` (including supervised metrics such as
:func:`shesha.lda_stability`), ``shesha.replicate``, ``shesha.sim``,
``shesha.diagnostics``, and ``shesha.profile`` run on these core dependencies
alone and do **not** require ``scikit-learn``.

Install from PyPI
-----------------

.. code-block:: bash

   pip install shesha-geometry

Optional dependencies
---------------------

``shesha`` defines optional extras for specialized workflows in ``shesha.bio``:

Biology extras (``anndata`` and ``scikit-learn``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install the ``bio`` extra for single-cell ``AnnData`` wrappers
(:func:`~shesha.bio.compute_coherence`, :func:`~shesha.bio.compute_magnitude`,
:func:`~shesha.bio.split_half_reproducibility`) and k-NN matched perturbation
coherence (:func:`~shesha.bio.perturbation_coherence` with ``method="knn"``,
:func:`~shesha.bio.perturbation_coherence_knn`,
:func:`~shesha.bio.compute_coherence_knn`):

.. code-block:: bash

   pip install "shesha-geometry[bio]"

If you only need one of those packages, you can install it directly:

.. code-block:: bash

   pip install anndata        # AnnData wrappers in shesha.bio
   pip install scikit-learn   # k-NN perturbation coherence (method="knn")

LOESS discordance (``statsmodels``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For nonlinear LOESS residuals in :func:`shesha.bio.discordance`
(``method="loess"``):

.. code-block:: bash

   pip install "shesha-geometry[loess]"

Install from source
-------------------

.. code-block:: bash

   git clone https://github.com/prashantcraju/shesha.git
   cd shesha
   pip install -e .
