Similarity Metrics
==================

``shesha.sim`` provides extrinsic similarity metrics — measuring how well two
representations align with each other. These are distinct from (and empirically
uncorrelated with) the intrinsic stability metrics in the core module.

CKA
---

:func:`shesha.sim.cka` computes Centered Kernel Alignment. Invariant to orthogonal
transformations and isotropic scaling; widely used for comparing neural network layers.

.. code-block:: python

   import shesha.sim as sim

   similarity = sim.cka(layer_a, layer_b)
   similarity_debiased = sim.cka(layer_a, layer_b, debiased=True)

Procrustes similarity and disparity
-----------------------------------

:func:`shesha.sim.procrustes_similarity` finds the best orthogonal alignment between
two representations of the same shape and returns one minus the squared residual
normalized by their total energy. More sensitive to outliers than CKA (~6× more
false alarms in stable regimes).

:func:`shesha.sim.procrustes_disparity` (also exported as
:func:`shesha.procrustes_disparity`) returns the residual Frobenius norm
:math:`\|\tilde{X} - \tilde{Y} R\|_F` after optimal orthogonal alignment,
supporting different feature dimensions via zero-padding. With ``scale=True``
(default), values lie in :math:`[0, \sqrt{2}]` and satisfy
``procrustes_similarity(X, Y) == 1 - disparity**2 / 2`` on same-shape inputs.

.. code-block:: python

   similarity = sim.procrustes_similarity(X, Y)
   disparity = sim.procrustes_disparity(X, Y)

RDM similarity (sim module)
----------------------------

:func:`shesha.sim.rdm_similarity` is an RSA-style RDM correlation. Rank-based and
robust to monotone transformations.

.. code-block:: python

   similarity = sim.rdm_similarity(X, Y, metric='cosine', method='spearman')

Bootstrap confidence intervals
------------------------------

All similarity metrics support optional bootstrap CIs via ``n_bootstrap_ci``.
Both representations are resampled with the same indices (paired bootstrap).
See :doc:`bootstrap_ci` for full details.

.. code-block:: python

   result = sim.cka(X, Y, n_bootstrap_ci=1000, seed=320)
   print(f"{result['mean']:.3f} [{result['ci_low']:.3f}, {result['ci_high']:.3f}]")
