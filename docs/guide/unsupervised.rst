Unsupervised Metrics
====================

These metrics require no labels and measure the internal geometric consistency
of a representation.

Feature split
-------------

:func:`shesha.feature_split` randomly partitions features into two halves, computes
an RDM for each half, and returns their Spearman correlation. High values indicate
that relational structure is distributed across the observed coordinate axes.

This is **not** a basis-invariant robustness score. Orthogonal rotations can
change ``feature_split`` while leaving pairwise Euclidean geometry unchanged.
See :doc:`caveats`.

.. code-block:: python

   import shesha
   stability = shesha.feature_split(X, n_splits=30, metric='cosine', seed=320)

Undefined distances raise by default (``nan_policy="raise"``). Sparse or
axis-aligned data can produce feature halves that are all zeros for some
samples; pass ``nan_policy="omit"`` to drop those pairs per split.

Uncertainty
-----------

``return_type="result"`` returns a :class:`shesha.StabilityResult` that
separates the sources of variation:

* ``estimate``: the full-data score (identical to the float return value).
* ``partition_sd`` and ``monte_carlo_se``: variability across random feature
  partitions, and the resulting Monte Carlo error of ``estimate``. Increase
  ``n_splits`` to reduce ``monte_carlo_se``.
* ``data_ci_low`` / ``data_ci_high``: an observation bootstrap
  (``n_bootstrap_ci``) that holds the full-data feature partitions fixed and
  drops pairs that refer to the same observation twice.

.. code-block:: python

   result = shesha.feature_split(
       X, n_splits=30, seed=320, n_bootstrap_ci=1000, return_type="result"
   )
   print(f"{result.estimate:.3f} ± {result.monte_carlo_se:.3f} (MC), "
         f"data CI [{result.data_ci_low:.3f}, {result.data_ci_high:.3f}]")

Rather than guessing whether ``n_splits=30`` is enough, set an accuracy
target. ``n_splits`` becomes the minimum, and partitions are drawn until the
Monte Carlo standard error is at most ``target_mc_se`` or ``max_splits``
(default ``max(n_splits, 500)``) is reached:

.. code-block:: python

   result = shesha.feature_split(
       X, n_splits=30, seed=320, target_mc_se=0.005, return_type="result"
   )
   print(result.n_valid_splits, result.metadata["converged"])

The older dictionary return (``n_bootstrap_ci`` without ``return_type``)
is unchanged; its ``mean`` key is the mean of bootstrap replicates, not the
full-data estimate. See :doc:`bootstrap_ci`.

Participation ratio and spectral profile
----------------------------------------

:func:`shesha.participation_ratio` measures effective linear dimensionality
(Gao et al., 2017): ``(sum λ)^2 / sum λ^2`` over the covariance eigenvalues.
It is 1 when one direction carries all variance and ``k`` when variance is
spread evenly over ``k`` directions. It is rotation-invariant, so it
complements the coordinate-axis view of ``feature_split``.

.. code-block:: python

   pr = shesha.participation_ratio(X)
   result = shesha.participation_ratio(X, n_bootstrap_ci=500, seed=320, return_type="result")

The sample estimate is biased downward when the number of samples is small
relative to the dimensionality, so compare values at matched sample sizes.

For a fuller eigenspectrum summary, :func:`shesha.spectral_profile` returns a
:class:`~shesha.SpectralProfile` containing ``participation_ratio``, the
covariance-eigenvalue Shannon ``effective_dimension`` (``exp(H(λ))``), the
singular-value ``effective_rank`` (Roy & Vetterli, 2007), numerical ``rank``,
and top-PC concentration (``top1_variance_ratio``, ``top_k_variance_ratio``,
and ``n_components_for_variance``):

.. code-block:: python

   spec = shesha.spectral_profile(X)
   print(spec.participation_ratio, spec.effective_dimension, spec.effective_rank)
   print(spec.top1_variance_ratio, spec.top_k_variance_ratio, spec.n_components_for_variance)

Rotation profile
----------------

Because :func:`shesha.feature_split` depends on the coordinate basis,
:func:`shesha.rotation_profile` compares the observed score against
Haar-random orthogonal rotations ``X @ Q`` (Mezzadri, 2007). A large negative
``delta = observed - rotated_mean`` indicates that relational structure is
concentrated onto individual observed axes rather than spread across a generic
basis:

.. code-block:: python

   rot = shesha.rotation_profile(X, n_rotations=20, n_splits=30, seed=320)
   print(f"observed={rot.observed:.3f}, rotated={rot.rotated_mean:.3f} ± {rot.rotated_sd:.3f}")

Feature-permutation null
------------------------

:func:`shesha.feature_permutation_null` tests whether cross-feature relational
consistency exceeds a structure-destroying null obtained by permuting sample
rows independently within each feature column. Every feature keeps its exact
marginal distribution (mean, variance, skewness, sparsity) while cross-feature
dependence is destroyed:

.. code-block:: python

   null = shesha.feature_permutation_null(X, n_permutations=100, n_splits=30, seed=320)
   print(f"observed={null.observed:.3f}, null={null.null_mean:.3f}, p={null.p_value:.4f}")

Diagnostic report
-----------------

To run a coordinated suite of metrics in a single call, use
:func:`shesha.diagnostic_report`. By default it computes ``feature_split``,
``spectral_profile``, ``rotation_profile``, and ``feature_permutation_null``
on ``X``, automatically adds supervised metrics when labels ``y`` are provided,
and automatically adds paired similarity and drift metrics when a comparison
representation ``Y`` is provided:

.. code-block:: python

   report = shesha.diagnostic_report(X, y=y, Y=Y, seed=320)
   print(report.summary())
   df = report.to_dataframe()

Pass ``methods="fast"`` to skip the rotation and permutation sweeps,
``include_convergence=True`` (or ``methods="all"``) to include
:func:`shesha.subsample_convergence`, or an explicit list of method names.

Pandas DataFrames
-----------------

All matrix-accepting functions accept numeric ``pandas.DataFrame`` inputs
(and ``pandas.Series`` for 1-D labels or identifiers). DataFrames are
converted positionally without reordering rows by ``.index``; pass explicit
``ids_a`` / ``ids_b`` to :func:`~shesha.replicate.replicate_stability` or
:func:`~shesha.replicate.anchor_profile_stability` when aligning rows by
identifier.

Deprecated: sample split and anchor stability
---------------------------------------------

.. warning::

   :func:`shesha.sample_split` and :func:`shesha.anchor_stability` are
   **deprecated and not scientifically valid**. They correlate distances
   between different observations. Both emit a ``FutureWarning`` and will be
   removed in a future release. Use :func:`shesha.replicate_stability` and
   :func:`shesha.anchor_profile_stability` with matched replicates instead;
   see :doc:`replicate`.
