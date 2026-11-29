Sources of Uncertainty
======================

A Shesha estimate can vary for three different reasons. They answer
different questions and are reported in different fields of
:class:`shesha.StabilityResult`. Do not combine them into one error bar
without stating which ones it includes.

.. list-table::
   :widths: 22 28 25 25
   :header-rows: 1

   * - Source
     - Question it answers
     - Reported as
     - Reduced by
   * - Data uncertainty
     - How much would the estimate change with a new sample of observations?
     - ``data_ci_low`` / ``data_ci_high``
     - More observations
   * - Feature-coordinate variability
     - How much do scores differ between random feature partitions?
     - ``partition_sd``, ``component_scores``
     - Nothing; it is a property of the representation
   * - Split Monte Carlo error
     - How precisely do the drawn partitions pin down the mean over all
       partitions?
     - ``monte_carlo_se``
     - More splits (``n_splits``, ``target_mc_se``)

Data uncertainty
----------------

Data uncertainty is sampling variability over observations: stimuli,
cells, or test inputs. It is the only one of the three that supports
statements about a population the observations were drawn from.

For estimators that compare pairwise distances (``feature_split``,
``replicate_stability``, ``rdm_similarity``, ``rdm_drift``), the interval
comes from an observation bootstrap that drops pairs referring to the same
observation twice. For ``feature_split``, the bootstrap holds the full-data
feature partitions fixed, so the interval excludes partition variability.
``anchor_profile_stability`` resamples probes and treats anchors as fixed.

CKA, Procrustes, the supervised metrics, and the bio metrics use
**half-samples without replacement**. Each resample keeps
:math:`m = \lfloor n/2 \rfloor` distinct observations: paired rows for
``X, Y``, rows stratified by label for ``X, y``, and each population
separately for control and perturbed cells. The spread of the half-sample
estimates :math:`\hat\theta^*_m` is rescaled to the full sample size
(delete-d jackknife, Shao & Wu, 1989) and reflected around the estimate
:math:`\hat\theta`:

.. math::

   \left[\hat\theta - s\,(q_{1-\alpha/2} - \hat\theta),\;
         \hat\theta - s\,(q_{\alpha/2} - \hat\theta)\right],
   \qquad s = \sqrt{m / (n - m)},

where :math:`q` are quantiles of :math:`\hat\theta^*_m`. Bounds are clipped
to the metric's range. ``metadata['interval_method']`` records which method
produced an interval.

Why not the ordinary bootstrap? A bootstrap resample draws rows with
replacement, so about a third of the observations repeat. Repeated rows add
zero-distance or self-similar pairs and leave fewer distinct observations.
That inflates CKA, Procrustes, and RDM correlations, and it breaks the
unbiased HSIC estimator behind debiased CKA. A percentile interval then
counts the estimator's finite-sample bias twice: once in the estimate and
again in the resamples. The half-sample interval contains no repeats. With
:math:`m = n/2`, reflecting removes bias of order :math:`1/n` from the
interval. For this reason the interval can exclude the point estimate when
that estimate is strongly biased, for example ``variance_ratio`` on labels
unrelated to the data.

The legacy dictionary returned when ``n_bootstrap_ci`` is set without
``return_type="result"`` is unchanged. It is a percentile bootstrap with
replacement, kept for backward compatibility. Prefer
``return_type="result"`` for inference.

Feature-coordinate variability
------------------------------

``feature_split`` draws random halves of the feature axes. ``partition_sd``
is the standard deviation of the per-split scores. It describes how unevenly
relational structure is spread over the observed coordinates. It is not
noise: it stays the same however many splits you draw, and it changes under
rotations of the feature basis (see :doc:`caveats`). Report it as a
descriptive property of the representation, not as a confidence interval.

Split Monte Carlo error
-----------------------

The reported ``feature_split`` estimate is the mean over a finite number of
random partitions. ``monte_carlo_se = partition_sd / sqrt(n_valid_splits)``
is the error of that mean relative to the average over all possible
partitions. It shrinks as splits are added. Use ``target_mc_se`` to keep
drawing partitions until it falls below a target. A useful default target is
a small fraction (for example a quarter) of the data standard error, so that
partition sampling does not inflate the data interval.

The M/N convergence diagnostic
------------------------------

:func:`shesha.subsample_convergence` re-evaluates a metric on subsamples of
size :math:`m` drawn without replacement from the :math:`n` observations
(default :math:`m/n \in \{0.25, 0.5, 0.75\}`). It reports the estimate
against :math:`m`, together with the full-sample standard error implied by
each subsample size. It also checks four things that data intervals take
for granted:

``bias_to_se``
   Estimated finite-sample bias at :math:`n`, in data standard errors. Above
   0.5, an interval that ignores bias covers less than about 92% at a
   nominal 95%.
``bias_rate``
   Exponent :math:`g` in :math:`\text{bias} \propto n^{-g}`. Half-sample
   intervals remove bias with :math:`g = 1`. Values below 0.75 mean
   the interval removes only part of the bias and will undercover.
``se_ratio``
   Spread of the implied standard errors across :math:`m`. Above 1.5, the
   :math:`1/\sqrt{n}` scaling behind every resampling interval fails, for
   example near a boundary or at a degenerate value such as CKA of unrelated
   inputs.
``mc_to_se``
   ``monte_carlo_se`` over the data standard error, for metrics that accept
   ``return_type="result"``. Above 0.25, increase ``n_splits`` or set
   ``target_mc_se``.

.. code-block:: python

   import shesha
   from shesha.sim import procrustes_similarity

   diag = shesha.subsample_convergence(procrustes_similarity, X, Y, resample_seed=0)
   diag.standard_error, diag.bias_to_se, diag.bias_rate, diag.converged
   for note in diag.warnings:
       print(note)

   # Supervised metrics: stratify subsamples by label
   shesha.subsample_convergence(shesha.variance_ratio, X, y, stratify=y)

   # Bio metrics: subsample control and perturbed populations separately
   shesha.subsample_convergence(
       shesha.bio.perturbation_effect_size, X_ctrl, X_pert, resample="independent"
   )

   # feature_split: data standard error versus split Monte Carlo error
   shesha.subsample_convergence(shesha.feature_split, X, seed=0, n_splits=30)

``converged=False`` does not mean the estimate is wrong. It means the
estimate depends on sample size or on the number of splits, and an
interval at this :math:`n` should not be read as population-level
uncertainty.

Coverage simulations
--------------------

``examples/ci_coverage_simulation.py`` draws repeated datasets from Gaussian
models whose population values are known in closed form. For each dataset
it records whether the legacy percentile bootstrap and the half-sample
interval contain the population value. Results at the defaults (200
datasets, 200 resamples, nominal 95%, 30 features, 5 latent dimensions):

.. list-table::
   :widths: 30 8 16 16 15 15
   :header-rows: 1

   * - Metric
     - n
     - Coverage, percentile
     - Coverage, half-sample
     - Center - truth, percentile
     - Center - truth, half-sample
   * - ``cka_linear``
     - 60
     - 0.740
     - 0.870
     - +0.0160
     - +0.0040
   * - ``cka_linear``
     - 200
     - 0.875
     - 0.885
     - +0.0047
     - +0.0002
   * - ``cka_debiased``
     - 60
     - 0.885
     - 0.935
     - +0.0087
     - +0.0036
   * - ``cka_debiased``
     - 200
     - 0.925
     - 0.910
     - +0.0021
     - +0.0001
   * - ``procrustes_similarity``
     - 60
     - 0.000
     - 0.000
     - +0.0992
     - +0.0484
   * - ``procrustes_similarity``
     - 200
     - 0.000
     - 0.005
     - +0.0560
     - +0.0229
   * - ``variance_ratio``
     - 60
     - 0.260
     - 0.950
     - +0.0647
     - -0.0031
   * - ``variance_ratio``
     - 200
     - 0.735
     - 0.935
     - +0.0189
     - -0.0014
   * - ``perturbation_effect_size``
     - 60
     - 0.000
     - 0.830
     - +0.6535
     - +0.1044
   * - ``perturbation_effect_size``
     - 200
     - 0.230
     - 0.920
     - +0.2416
     - +0.0146

``center - truth`` is the mean interval midpoint minus the population
value; positive values mean the interval sits too high. With 200 datasets,
a coverage estimate has a Monte Carlo standard error of about 0.015. In
summary:

- The percentile bootstrap misses almost entirely on the high side. For
  ``variance_ratio`` and ``perturbation_effect_size``, whose bias is of
  order :math:`1/n`, it covers 0-74% at a nominal 95%.
- Half-sample intervals recentre every metric except Procrustes on the
  population value. They reach 92-95% coverage for ``variance_ratio`` and
  ``perturbation_effect_size`` at :math:`n = 200`, and 87-94% for CKA.
- Procrustes similarity has bias that shrinks like :math:`1/\sqrt{n}` and
  exceeds the interval width. With 30 features, neither interval covers the
  population value at these sample sizes. ``subsample_convergence`` flags
  this case through ``bias_rate``.

Reproduce or extend the table with::

   python examples/ci_coverage_simulation.py --reps 500 --resamples 500

References
----------

Shao, J., & Wu, C. F. J. (1989). A general theory for jackknife variance
estimation. *Annals of Statistics*, 17(3), 1176-1197.

Politis, D. N., & Romano, J. P. (1994). Large sample confidence regions
based on subsamples under minimal assumptions. *Annals of Statistics*,
22(4), 2031-2050.
