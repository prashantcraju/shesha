Drift Metrics
=============

Drift metrics compare two representations ``X`` and ``Y`` (e.g. before/after fine-tuning).

RDM similarity
--------------

:func:`shesha.rdm_similarity` computes the Spearman correlation between the RDMs of
``X`` and ``Y``. Returns a value in [-1, 1]; higher means more similar geometry.

.. code-block:: python

   similarity = shesha.rdm_similarity(X_before, X_after)

RDM drift
---------

:func:`shesha.rdm_drift` is simply ``1 - rdm_similarity``. Returns a value in [0, 2];
higher means more representational change.

.. code-block:: python

   drift = shesha.rdm_drift(X_before, X_after)

Procrustes disparity
--------------------

:func:`shesha.procrustes_disparity` finds the optimal orthogonal transformation
``R`` aligning ``Y`` to ``X`` and returns the residual Frobenius norm
:math:`\|\tilde{X} - \tilde{Y} R\|_F` after optional column centering
(``center=True``) and unit Frobenius normalization (``scale=True``). If ``X``
and ``Y`` have different feature counts, the narrower matrix is zero-padded.

With ``scale=True`` (default), values lie in :math:`[0, \sqrt{2}]` (0 means
exact alignment up to orthogonal transformation; :math:`\sqrt{2}` means
orthogonal column spaces), and when ``X`` and ``Y`` share the same shape,
``shesha.sim.procrustes_similarity(X, Y) == 1 - d**2 / 2``. With ``scale=False``,
the raw Frobenius residual norm in :math:`[0, \infty)` is returned.

.. code-block:: python

   disparity = shesha.procrustes_disparity(X_before, X_after)

Monitoring fine-tuning
----------------------

.. code-block:: python

   import shesha

   X_initial = model.encode(data)
   for epoch in range(10):
       train_one_epoch(model)
       X_current = model.encode(data)
       stability = shesha.feature_split(X_current, seed=320)
       drift = shesha.rdm_drift(X_initial, X_current)
       print(f"Epoch {epoch}: stability={stability:.3f}, drift={drift:.3f}")

Bootstrap confidence intervals
------------------------------

Drift metrics support optional bootstrap CIs via ``n_bootstrap_ci``.
See :doc:`bootstrap_ci` for full details.

.. code-block:: python

   result = shesha.rdm_drift(X_before, X_after, n_bootstrap_ci=1000, seed=320)
   print(f"{result['mean']:.3f} [{result['ci_low']:.3f}, {result['ci_high']:.3f}]")
