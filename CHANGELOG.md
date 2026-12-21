# Changelog

All notable changes to the `shesha` package will be documented in this file.

## [Unreleased]

### Added

- **Scientific regression tests (`tests/test_scientific_regression.py`, #31)**: comprehensive regression suite verifying ID alignment restoration (including simultaneous permutations of both replicates, `MultiIndex`/Series/string/int IDs, and `nan_policy="omit"`), collapse of correspondence for misordered unlabeled rows and explicit rejection of incomplete/mismatched IDs, exact unity for identical replicates and geometric invariances, strict monotonic degradation under increasing noise across matched-replicate, similarity, and feature-split estimators, and explicit handling of duplicate observations, partial/complete distance ties, and missing IDs.
- **Diagnostic report (`shesha.report`, #27)**: `shesha.diagnostic_report(X, y=None, Y=None, *, methods=None, include_convergence=False, ...)` -> `DiagnosticReport`. Runs a coordinated multi-method suite in one call: defaults to `feature_split`, `spectral_profile`, `rotation_profile`, and `feature_permutation_null` on `X`, automatically adds supervised metrics (`variance_ratio`, `supervised_alignment`, `class_separation_ratio`, and binary `lda_stability`) when `y` is passed, and automatically adds paired comparison metrics (`rdm_similarity`, `rdm_drift`, `cka_linear`, `cka_debiased`, and same-shape `procrustes_similarity`) when `Y` is passed. Supports `methods="fast"`, `methods="all"`, explicit method lists, `method_kwargs` overrides, `n_bootstrap_ci`, positional `pandas.DataFrame` / `Series` inputs, and `DiagnosticReport.summary()`, `.to_dataframe()`, `.to_dict()`, and aggregated `.warnings`.
- `shesha.procrustes_disparity(X, Y, center=True, scale=True, n_bootstrap_ci=None, ci=0.95, seed=None, return_type="float", verbose=False)` (#2): orthogonal Procrustes residual Frobenius norm `||X_tilde - Y_tilde @ R||_F` after optimal alignment (Schönemann, 1966; Williams et al., 2021), exported in `shesha.core`, top-level `shesha`, and `shesha.sim`. Supports different feature dimensions via zero-padding, positional `pandas.DataFrame` inputs, legacy bootstrap CI dicts, and half-sample `StabilityResult` intervals (`return_type="result"`). Range is `[0, sqrt(2)]` when `scale=True` (satisfying `sim.procrustes_similarity(X, Y) == 1 - d**2 / 2` on same-shape inputs) and `[0, inf)` when `scale=False`.

### Fixed

- **Missing ID and label validation (`shesha/_validate.py`, #31)**: `ids_a`, `ids_b`, `anchor_ids`, `probe_ids`, and label arrays `y` now uniformly reject `None`, `np.nan`, `pd.NA`, and `NaT` across Python lists (including mixed string/NaN lists before NumPy string coercion), NumPy arrays, `pandas.Series`, `pandas.Index`, and `pandas.MultiIndex`.
- **Constant-RDM warning in `replicate_stability` (`shesha/replicate.py`, #31)**: `replicate_stability(..., return_type="result")` now records an explicit warning when all pairwise distances are tied or fewer than 3 valid pairs remain.

---

## [0.3.3] - 2026-12-13

### Added

- **Geometry profiles and null diagnostics (`shesha.profile`, #28)**:
  - `shesha.spectral_profile(X, *, center=True, top_k=(1, 5, 10), variance_thresholds=(0.90, 0.95))` -> `SpectralProfile`: summarizes `participation_ratio` (Gao et al., 2017), covariance-eigenvalue Shannon `effective_dimension` (`exp(H(λ))`), singular-value `effective_rank` (Roy & Vetterli, 2007), numerical `rank`, and top-PC concentration (`top1_variance_ratio`, `top_k_variance_ratio`, `n_components_for_variance`, `explained_variance_ratio`).
  - `shesha.rotation_profile(X, *, n_rotations=20, n_splits=30, metric="cosine", seed=None, max_samples=1600, nan_policy="raise", ci=0.95, verbose=False)` -> `RotationProfile`: compares `feature_split` in the observed coordinate basis against Haar-uniform random orthogonal rotations `X @ Q` (Mezzadri, 2007), reporting `observed`, `rotated_mean`, `rotated_sd`, `rotated_ci_low`/`rotated_ci_high`, `delta`, `z_score`, and `rotated_scores`.
  - `shesha.feature_permutation_null(X, *, n_permutations=100, n_splits=30, metric="cosine", seed=None, max_samples=1600, nan_policy="raise", ci=0.95, verbose=False)` -> `PermutationNullResult`: tests whether `feature_split` exceeds a column-permutation null (rows permuted independently per feature column), reporting `observed`, `null_mean`, `null_sd`, `null_ci_low`/`null_ci_high`, `excess`, `z_score`, and exact Monte Carlo `p_value` with `+1` correction (Phipson & Smyth, 2010).
- **Colab tutorial (`tutorials/spectral_profile_tutorial.ipynb`)**: interactive CPU-friendly notebook demonstrating `spectral_profile`, `rotation_profile`, `feature_permutation_null`, positional `pandas.DataFrame` inputs, `verbose=True` progress reporting, and a simulated 10-layer diagnostic trajectory.
- **Bootstrap progress reporting (#10)**: added `verbose: bool = False` across all bootstrap CI and data-interval estimators (both legacy dict and `return_type="result"` paths), `subsample_convergence`, `rotation_profile`, and `feature_permutation_null`. Prints periodic progress updates with elapsed time without affecting numerical results or `StabilityResult` equality.
- **Pandas DataFrame input support (#12)**: all matrix-accepting functions now support numeric `pandas.DataFrame` inputs positionally (and `pandas.Series`/`pandas.Index` for 1-D labels/identifiers), handling nullable pandas dtypes (`Int64`, `Float64`, `boolean`), string/categorical label Series (including in `supervised_alignment`), and raising clear `ValueError` messages for non-numeric columns or missing values (`pd.NA` / `NaN`).

### Changed

- **Installation documentation (#5)**: updated `docs/installation.rst`, `README.md`, `README_PYPI.md`, and `shesha.bio` `ImportError` hints to accurately document Python 3.9+ and `pandas >= 1.3`, clarify that core/supervised metrics including `lda_stability` require no `scikit-learn`, and document both the `[bio]` (`anndata`, `scikit-learn` for k-NN coherence) and `[loess]` (`statsmodels` for LOESS discordance) optional extras.
- `shesha.shesha(X, y, variant="variance", **kwargs)` now forwards `**kwargs` to `variance_ratio`.
- `shesha.bio.perturbation_effect_size` now validates inputs with `as_2d_array`, matching feature dimensions, `n_bootstrap_ci`, and `ci`.

---

## [0.3.2] - 2026-11-30

### Added

- `shesha.participation_ratio(X, center=True, n_bootstrap_ci=None, ci=0.95, seed=None, return_type="float")`: effective linear dimensionality `(sum λ)^2 / sum λ^2` over the eigenvalues of the feature covariance (Gao et al., 2017). It ranges from 1 (one dominant direction) to the rank of `X`, is invariant to rotation and isotropic scaling, and returns NaN for zero-variance input or fewer than 2 samples. `return_type="result"` gives a half-sample data interval clipped to `[1, rank cap]`. Documented in `guide/unsupervised` and `api/core`.

---

## [0.3.1] - 2026-11-28

Sampling-calibration release. Point estimates are unchanged except for `sim.cka_debiased` (see **Fixed**). Data intervals in `StabilityResult` for CKA, Procrustes, the supervised metrics, and the bio metrics now use a new method.

### Changed

- **Duplicate-free data intervals.** With `return_type="result"`, the data interval for `sim.cka`, `sim.cka_linear`, `sim.cka_debiased`, `sim.procrustes_similarity`, `variance_ratio`, `supervised_alignment`, `class_separation_ratio`, `lda_stability`, `bio.perturbation_coherence` and `bio.perturbation_effect_size` no longer comes from a with-replacement bootstrap. It uses `n_bootstrap_ci` half-samples drawn without replacement:
  - paired rows for `X, Y`;
  - rows stratified by label for `X, y`;
  - control and perturbed populations separately for the bio metrics.

  The spread is rescaled by `sqrt(m / (n - m))` (delete-d jackknife) and reflected around the full-data estimate, and bounds are clipped to the metric's range. Resamples never repeat an observation, so they add no zero-distance or self-similar pairs, and first-order (1/n) finite-sample bias is removed. As a result, an interval can exclude a strongly biased point estimate. `metadata` records `interval_method`, `subsample_size` and the resampling unit. Skipped resamples are reported as "half-sample resamples".
- The legacy dictionary returned by `n_bootstrap_ci` without `return_type="result"` is unchanged (percentile bootstrap with replacement).
- `shesha.rdm_similarity`, `shesha.sim.rdm_similarity` and `shesha.rdm_drift` share one implementation (`replicate.paired_rdm_estimator`). Outputs, signatures and seeded results are unchanged. This removes duplicated code reported by CodeFactor.

### Added

- `shesha.subsample_convergence(func, *arrays, fractions=(0.25, 0.5, 0.75), n_resamples=100, resample="paired", stratify=None, resample_seed=None, **kwargs)`: an M/N convergence diagnostic. It re-evaluates any metric on subsamples of size `m` drawn without replacement from the `n` observations. It returns a `shesha.SubsampleDiagnostic` with the subsample-size curve and the implied full-sample standard error, and runs four checks:
  - `bias_to_se`: finite-sample bias at `n` in data standard errors (fails above 0.5);
  - `bias_rate`: estimated exponent of the bias decay (fails below 0.75, where half-sample intervals undercorrect);
  - `se_ratio`: stability of the implied standard error across `m` (fails above 1.5, where `1/sqrt(n)` scaling breaks);
  - `mc_to_se`: split Monte Carlo error relative to the data standard error, for metrics with `return_type="result"` (fails above 0.25, or when fewer than 10 splits are valid).

  `converged`, `warnings` and `to_dict()` summarize the result.
- `examples/ci_coverage_simulation.py`: coverage simulation against closed-form population values for linear and debiased CKA, Procrustes, `variance_ratio` and `perturbation_effect_size`, comparing the legacy percentile bootstrap with the half-sample interval. At n = 200 (200 datasets, nominal 95%), coverage rose from 0.735 to 0.935 for `variance_ratio` and from 0.230 to 0.920 for `perturbation_effect_size`. CKA intervals are recentred on the population value. Procrustes with 30 features per observation still undercovers under both methods, because its bias decays like `1/sqrt(n)`; the diagnostic flags this.
- Documentation: new guide page `guide/uncertainty` covering data uncertainty, feature-coordinate variability (`partition_sd`), split Monte Carlo error (`monte_carlo_se`), the M/N diagnostic and the coverage table. Also new: API page `api/diagnostics`, an updated bootstrap guide and `StabilityResult` docstring, and a README / PyPI known-limitations entry.
- `tests/test_calibration.py` covers half-sample construction (no repeated rows, stratification, independent populations), the reflected-interval formula, result metadata, small coverage checks against known population values, and the diagnostic's checks, determinism, serialization and validation. A reference test checks `cka_debiased` against the unbiased HSIC formula.

### Fixed

- **`sim.cka_debiased` was not debiased.** The leading `tr(KL)` term kept the Gram diagonals and used double-centred Gram matrices, which reduced the estimator to approximately standard CKA. For example, it returned 0.64 for independent 30 x 50 inputs, where the unbiased estimator gives about 0.09. It now implements the unbiased HSIC estimator (Song et al., 2012) with every diagonal term removed, and matches the reference formula and Kornblith et al.'s unbiased centering to machine precision. Values near 0, possibly slightly negative, indicate unrelated representations. Results computed with `cka_debiased` (or `cka(debiased=True)`) in earlier versions should be recomputed.

### Known limitations

- Half-sample intervals remove bias of order 1/n only. Estimators whose bias decays more slowly, or whose `1/sqrt(n)` scaling fails (for example CKA of unrelated inputs or Procrustes with many features per observation), can still undercover. Run `subsample_convergence` before treating an interval as population-level uncertainty.
- RDM-based intervals (`feature_split`, `replicate_stability`, `rdm_similarity`, `rdm_drift`) still use the duplicate-aware percentile bootstrap introduced in 0.3.0.

---

## [0.3.0] - 2026-10-26

Statistical redesign. This release contains breaking changes; see **Changed (breaking)**.

### Added

- `shesha.replicate_stability(X_a, X_b, *, ids_a=None, ids_b=None, ...)`: matched-replicate RDM stability. Row `i` of both inputs must be the same observation; corresponding RDM entries therefore describe the same pair. Optional unique `ids_a` / `ids_b` reorder `X_b` to `X_a` and are rejected when duplicated, one-sided, or not identical as sets. Replaces `sample_split`.
- `shesha.anchor_profile_stability(X_a, X_b, anchor_ids, probe_ids=None, ...)`: for each anchor, correlates its distance profile over a shared probe set across replicates and averages over anchors. Anchors and probes are selected by identifier (or row index) and must be disjoint; at least 3 probes are required. Replaces `anchor_stability`.
- `shesha.StabilityResult`: frozen dataclass returned when `return_type="result"`. Fields: `estimate` (always the full-data value), `data_ci_low` / `data_ci_high` / `ci_level` (observation bootstrap), `partition_sd` and `monte_carlo_se` (random-partition variability), `n_valid_splits`, `n_bootstraps`, `component_scores` (per split or per anchor), `warnings`, and `metadata` (estimator, configuration, input shape, seed, package version). `to_dict()` is JSON-serializable and `float(result)` returns the estimate.
- `feature_split(..., return_type="result")`: separates partition uncertainty from dataset uncertainty. The estimate equals the float return value. The data interval resamples observations while holding the full-data feature partitions fixed.
- **Convergence-based splits**: `feature_split(..., target_mc_se=..., max_splits=...)` treats `n_splits` as a minimum and keeps drawing partitions until the Monte Carlo standard error is at most `target_mc_se` or `max_splits` (default `max(n_splits, 500)`) is reached. Partitions come from the same random stream, so the first `n_splits` match a fixed-split run. Non-convergence emits a `UserWarning` (float return) or is reported in `metadata["converged"]` and `warnings`.
- `return_type="result"` on every metric with `n_bootstrap_ci`: `variance_ratio`, `supervised_alignment`, `class_separation_ratio`, `lda_stability`, `rdm_similarity`, `rdm_drift`, `sim.cka`, `sim.cka_linear`, `sim.cka_debiased`, `sim.procrustes_similarity`, `sim.rdm_similarity`, `bio.perturbation_coherence`, and `bio.perturbation_effect_size`. The estimate always equals the float return value. `monte_carlo_se` is `0.0` for deterministic metrics and NaN for metrics with unsummarized internal subsampling.
- Bootstrap intervals for `replicate_stability`, `anchor_profile_stability`, `feature_split`, `rdm_similarity`, `rdm_drift`, and `sim.rdm_similarity` in `StabilityResult` drop pairs that refer to the same observation twice. The legacy dictionary bootstraps keep those zero self-distances, which biases RDM agreement upward.
- `shesha.replicate` module and docs pages (`guide/replicate`, `api/replicate`); `tests/test_replicate.py` covering identity, independence, monotonic noise degradation, ID alignment and rejection, NaN policies, duplicate-pair exclusion, result fields, and the 0.2.x counterexample where the legacy estimators score about 0 on redundant geometry; `tests/test_results.py` covering the result contract across all metrics and convergence behavior.

### Known limitations

- Data intervals for CKA, Procrustes, the supervised metrics, and the bio metrics still come from each metric's standard resampling, which duplicates observations. For similarity metrics this can bias the interval upward relative to the estimate.

### Changed (breaking)

- **`nan_policy` defaults to `"raise"`** in `compute_rdm`, `feature_split`, `sample_split`, `anchor_stability`, `rdm_similarity`, `rdm_drift`, and `shesha.sim.rdm_similarity`. Undefined distances (zero or constant vectors under cosine or correlation distance, including all-zero feature halves in sparse data) now raise `ValueError`. Pass `nan_policy="omit"` or `"propagate"` to handle them; `"replace"` still fills `1.0` and now emits `UserWarning` instead of `FutureWarning`.
- **Undocumented SciPy metrics are rejected.** Each function accepts only its documented metric set, as announced in 0.2.29.
- `sample_split` and `anchor_stability` are **deprecated** and will be removed in a future release. Their `FutureWarning` now points to `replicate_stability` and `anchor_profile_stability`. Finite-distance results are unchanged.

### Changed

- `feature_split` documents that the dictionary bootstrap `mean` is the mean of bootstrap replicates, not the full-data estimate.
- User guide, caveats, bootstrap guide, README / PyPI known limitations, and `examples/tutorial.py` use the matched-replicate estimators and the new `nan_policy` default.
- `class_separation_ratio` and the legacy anchor statistic were split into helpers to satisfy the complexity check; outputs are bit-identical.
- `tutorials/crispr_tutorial.ipynb`: removed the biological interpretation section and interpretive claims; the notebook is now a data demonstration.
- Version `0.3.0` in `pyproject.toml`, `CITATION.cff`, and the `CONTRIBUTING.md` release example.

---

## [0.2.29] - 2026-09-06

Safety release. Finite-distance calculations for `sample_split` and `anchor_stability` are unchanged; undefined distances now follow `nan_policy`. Their outputs must not be used for scientific inference.

### Fixed

- `sample_split`: the function independently draws two subsets and correlates their condensed RDMs. Corresponding entries do not refer to the same observation pairs, so the estimand is not scientifically identifiable. Finite-distance calculations are unchanged. A `FutureWarning` is now emitted on every call (including `shesha(..., variant='sample_split')`). 0.3.0 will replace this with a matched-replicate API (`replicate_stability`).
- `anchor_stability`: fixed anchors are compared to two different probe sets, so corresponding columns do not refer to the same observations. Rank-normalizing does not restore correspondence. Finite-distance calculations are unchanged. A `FutureWarning` is now emitted on every call (including `shesha(..., variant='anchor')`). 0.3.0 will replace this with a matched-observation API (`anchor_profile_stability`).
- `feature_split` **basis dependence**: the score measures coordinate-axis redundancy, not basis-invariant geometry. Orthogonal rotations can change the score while leaving pairwise Euclidean RDMs unchanged. This is now stated in the docstring, user guide, README / PyPI known-limitations section, and `docs/guide/caveats.rst`. The rotation example (`examples/similarity_comparison.py`) no longer claims the score is invariant.
- **Undefined distances**: RDM paths now take `nan_policy` (`replace`, `raise`, `omit`, `propagate`). Default is `replace` (fill `1.0`) across RDM paths for a consistent 0.2.29 API; this intentionally changes undefined-distance behavior in `compute_rdm`, `sample_split`, `anchor_stability`, and `shesha.sim.rdm_similarity`. Behavior is unchanged when all computed distances are finite. A `FutureWarning` is emitted when replacement occurs, and the default becomes `raise` in 0.3.0. `propagate` now makes the entire estimator undefined. `compute_rdm` rejects `omit` when removing entries would break condensed-RDM indexing; paired estimators omit aligned pairs.
- **Duplicate RDM implementations**: `shesha.rdm_similarity` and `shesha.sim.rdm_similarity` had different parameter order and divergent edge-case behavior (zero-vector NaNs; `n < 3` returned `NaN` vs `0.0`). They now share `shesha/_rdm.py`. Public signatures, including positional argument order, are unchanged. Both return `NaN` when there are fewer than 3 samples.
- **Procrustes similarity**: corrected the alignment direction and replaced element-wise mean residual scaling with total-energy normalization. Perfect orthogonal rotations now score 1.0, while unrelated representations no longer collapse toward 1.0 as dimensionality grows.
- **Similarity examples**: corrected six docstring imports from the nonexistent `shesha.similarity` module to `shesha.sim`; rebuilt `examples/similarity_comparison.py` from controlled constructions whose runtime values match the stated scenarios.
- **Legacy distance metrics**: undocumented SciPy `pdist`/`cdist` metric names accepted by earlier releases remain available in 0.2.29 with a `FutureWarning`; only each function's documented metric set will remain in 0.3.0.
- **Input validation**: public `core` / `sim` functions (and `perturbation_coherence`) now raise on non-2D inputs, non-finite values, mismatched sample/label lengths, unsupported metrics, invalid fractions, undersized classes, and non-positive split/bootstrap counts. Paired bootstrap paths validate sample counts before resampling. Valid-but-unestimable shapes (too few samples or features) still return `NaN`.
- **Reproducibility**: seeded `perturbation_coherence` bootstrap CIs now forward the seed to inner subsampling. `split_half_reproducibility` derives per-perturbation seeds from a stable BLAKE2 digest instead of process-randomized Python `hash()`.
- **Safety warnings**: removed the public `_skip_estimand_warning` escape hatch; private point-estimate helpers avoid duplicate bootstrap warnings.



### Added

- `shesha/_validate.py`: shared helpers for 2D/finite checks, label length, metrics, fractions, CI level, and `nan_policy`.
- `shesha/_rdm.py`: single internal RDM compute/similarity implementation.
- `shesha/py.typed`: PEP 561 marker included in wheels; source distributions include the documentation tree and caveats page. Test modules are excluded from the installed wheel.
- `docs/guide/caveats.rst` ("What Shesha does not establish"), linked from the docs index, unsupervised guide, and README / PyPI.
- `tests/test_semantic_regression.py`: property tests for `feature_split` (redundant structure vs noise, axis concentration, orthogonal rotation, feature permutation, per-sample cosine scaling, Monte Carlo error), invalid-estimator warnings and near-zero scores on unmatched-sample constructions, RDM self-similarity / core–sim equivalence / positional signatures, and `nan_policy` raise/replace/propagate.
- CI: `ruff check` and `black --check`; isolated built-wheel tests; a warning-clean Sphinx documentation build; Python 3.13 in the test matrix.
- `.github/workflows/publish.yml`: tag-triggered (`v*`) build, GitHub-verified signed-tag and `main` ancestry checks, tag/package version validation, isolated wheel smoke test, Trusted Publishing to PyPI, and GitHub Release.
- `CONTRIBUTING.md` release section (single-source version, signed tags, Trusted Publishing environment name `pypi`).



### Changed

- Version is single-sourced from `pyproject.toml` (`0.2.29`). `shesha.__version__` and the Sphinx `release` read it.
- `CITATION.cff` release metadata updated to version `0.2.29` and `2026-09-06`.
- `shesha()` unified-interface docs mark `sample_split` and `anchor` as invalid estimands.
- Unsupervised and bootstrap-CI guides: rewrite `sample_split` / `anchor_stability` as compatibility-only; CIs on those functions inherit the same invalid estimand.
- `examples/tutorial.py`: sample-split / anchor sections and the variant chooser no longer recommend those estimators for inference.
- `dev` extras include `build` and `twine` for local release checks.
- Package and tests formatted to satisfy the new lint job (`black`, `ruff`).

---



## [0.2.28] - 2026-09-05



### Changed

- `shesha.bio` **terminology**: renamed "stability" to "coherence" throughout the bio API
(`perturbation_stability` → `perturbation_coherence`, `compute_stability` →
`compute_coherence`, plus whitened/k-NN wrappers). Related parameters
(`stability_col` → `coherence_col`) and result columns (`high_stability_mean` /
`low_stability_mean` → `high_coherence_mean` / `low_coherence_mean`) follow the same
rename. Docs (`docs/guide/bio.rst`, `docs/quickstart.rst`, `docs/guide/bootstrap_ci.rst`),
tests, examples (`anndata_advanced_stability.py` → `anndata_advanced_coherence.py`),
and the CRISPR / steering-vector tutorials updated to match. Core geometric
stability metrics (`feature_split`, `anchor_stability`, `lda_stability`, etc.)
are unchanged.
- **README / README_PYPI**: added pronunciation guide for Shesha (**SHAY-shuh**, `/ˈʃeɪʃə/`).



### Removed

- `tutorials/crispr_split_half_tutorial.ipynb`: removed the CRISPR Split-Half
Reproducibility tutorial and its Colab links from `README.md` / `README_PYPI.md`.

---



## [0.2.27] - 2026-07-12



### Fixed

- **LLM embeddings / drift tutorials**: `load_dataset("glue", "sst2")` updated to
`load_dataset("nyu-mll/glue", "sst2")` for current Hugging Face Hub namespace rules.
- **Drift tutorial LoRA section**: pin `peft>=0.18.0,<0.19.0` to avoid Colab's bundled
`torchao<0.16` incompatibility with newer peft; consolidated duplicate LoRA cells.

---



## [0.2.26] - 2026-06-21



### Changed

- **CRISPR tutorials**: install instructions now use `pip install "shesha-geometry[bio]"`
so `anndata` and `scikit-learn` are pulled in via the `[bio]` extra (required by
`shesha.bio`).

---



## [0.2.25] - 2026-06-18



### Changed

- **Drop Python 3.8 support**: removed from CI matrix and `requires-python` (EOL Oct 2024;
`anndata` no longer supports it). Minimum supported Python is now **3.9**.
- `pyproject.toml` **license field**: migrated from deprecated TOML table format
(`license = {text = "MIT"}`) to SPDX string (`license = "MIT"`); removed redundant
`License :: OSI Approved :: MIT License` classifier.
- **CI**: updated `codecov/codecov-action` v4 → v5 (Node.js 24 compatibility); updated
`black` target-version to py39–py312.

---



## [0.2.24] - 2026-06-18



### Changed

- `anndata` **is now an optional dependency**: moved from required `dependencies` to the
`[bio]` optional extra. Install with `pip install shesha-geometry[bio]` for `shesha.bio`
workflows. The core package (`shesha.core`, `shesha.sim`) remains lightweight with only
`numpy`, `scipy`, and `pandas` as required dependencies. `anndata` is also included in
`[dev]` to ensure the full test suite runs in CI.
- `CONTRIBUTING.md`: updated linting instructions from `flake8` to `ruff`, matching the
actual tooling configured in `pyproject.toml`.
- `README.md` **/** `README_PYPI.md`: added `pip install shesha-geometry[bio]` install
instructions to the Installation section.



### Added

- **GitHub issue templates** (`.github/ISSUE_TEMPLATE/`): bug report and feature request
templates for structured community contributions.
- **GitHub PR template** (`.github/pull_request_template.md`): standardized pull request
checklist covering tests, formatting, and linting.

---



## [0.2.23] - 2026-06-17



### Added

- `discordance` (`shesha.bio`): Identifies perturbations that deviate from the expected
stability-magnitude relationship. Supports three methods:
  - `"linear"` (default): OLS residual, sign-flipped and z-scored.
  - `"rank"`: rank(Mp) - rank(Sp), z-scored. Non-parametric and robust to outliers.
  - `"loess"`: LOWESS local regression residual, sign-flipped and z-scored. Captures
  nonlinear magnitude-stability trends. Requires `statsmodels` (optional dependency).
- **Optional dependency** `loess`: `pip install shesha-geometry[loess]` installs `statsmodels`
for LOESS-based discordance.
- Tests for all three discordance methods in `tests/test_split_half.py`.
- Documentation for `discordance` in `docs/guide/bio.rst`.

---



## [0.2.22] - 2026-06-15



### Added

- `tutorials/crispr_split_half_tutorial.ipynb`: End-to-end Colab tutorial for split-half
reproducibility on the Norman 2019 CRISPRa dataset. Covers preprocessing, computing
`split_half_reproducibility`, computing `magnitude_matched_comparison`, Spearman
correlation analysis, and a 3-panel figure (Sp vs reproducibility, Mp vs reproducibility,
magnitude-matched bar chart). Includes interpretation guide and quick-reference table.

---



## [0.2.21] - 2026-06-14



### Added

- `split_half_reproducibility` (`shesha.bio`): AnnData-compatible function that measures
per-perturbation effect-direction reproducibility via repeated 50/50 random cell splits.
For each perturbation, cells are split into two independent halves, a shift vector relative
to the control centroid is computed for each half, and the cosine similarity between the two
halves is averaged over `n_splits` (default 50). Returns a `pd.DataFrame` indexed by
perturbation with columns `split_half_cosine` and `n_cells`.
- `magnitude_matched_comparison` (`shesha.bio`): Confound-control utility that bins
perturbations by effect magnitude, then within each bin compares mean split-half cosine
between the high-stability and low-stability halves. Returns a `pd.DataFrame` with per-bin
statistics including `difference`, `within_bin_rho`, and `within_bin_pvalue`. Controls for
the SNR confound where larger-effect perturbations may appear more reproducible.
- `_split_half_cosine` (`shesha.bio`): Low-level numpy implementation of the split-half
cosine kernel, reusable independently of AnnData.
- `tests/test_split_half.py`: 20 pytest tests covering `_split_half_cosine`,
`split_half_reproducibility`, and `magnitude_matched_comparison` (signal recovery,
determinism, min-cells filtering, column validation, NaN handling, custom column names).



### Changed

- `pyproject.toml`: added `pandas>=1.3` as an explicit dependency (previously a transitive
dependency via `anndata`; now required directly by `shesha.bio`).

---



## [0.2.20] - 2026-05-28



### Added

- **Bootstrap confidence intervals** (outer bootstrap on input data): optional `n_bootstrap_ci` and `ci` parameters on supported public metrics in `shesha.core`, `shesha.bio`, and `shesha.sim`. When `n_bootstrap_ci` is set, those functions return a dict with `mean`, `ci_low`, `ci_high`, `std`, `n_bootstraps`, and `ci_level`; default behaviour (no `n_bootstrap_ci`) still returns a `float`.
- `shesha/_utils.py`: shared helpers `bootstrap_ci`, `bootstrap_ci_two_sample`, and `bootstrap_ci_bio` for single-matrix, paired two-sample, and independent two-population resampling.
- `tests/test_bootstrap_ci.py`: tests for CI dict structure, backward compatibility, determinism, and coverage across core, bio, and sim.
- Read the Docs user guide `docs/guide/bootstrap_ci.rst`; CI examples added to existing guides and quickstart.



### Changed

- Core metrics with CI support: `feature_split`, `sample_split`, `anchor_stability`, `variance_ratio`, `supervised_alignment`, `class_separation_ratio`, `lda_stability`, `rdm_similarity`, `rdm_drift`.
- Bio metrics with CI support: `perturbation_stability`, `perturbation_effect_size`.
- Sim metrics with CI support: `cka`, `cka_linear`, `cka_debiased`, `procrustes_similarity`, `rdm_similarity`.

---



## [0.2.18] - 2026-05-26



### Changed

- `tutorials/crispr_tutorial.ipynb`: restored `pt.dt.norman_2019()` loading and standard optional install cell. Added notes that the Norman 2019 dataset (~111k cells) is too large for the standard free Google Colab runtime; recommend Colab Pro, a local machine, or more RAM.

---



## [0.2.17] - 2026-05-25



### Changed

- Simplified `README.md` and `README_PYPI.md`: removed inline API reference, variants, examples, and testing sections in favour of a link to the ReadTheDocs documentation site. Tutorials and citation blocks retained.
- Updated logo reference in `README.md` to use the local `assets/shesha-logo.jpg` path; `README_PYPI.md` retains the absolute URL for PyPI rendering.



### Fixed

- `paper/paper.bib`: corrected `vandenBosch2025` entry — changed `publisher = {openRxiv}` to `journal = {bioRxiv}`, updated URL scheme to `https://doi.org/`, and lowercased the `month` macro.

---



## [0.2.15] - 2026-04-15



### Added

- Read the Docs documentation site with full Sphinx setup (`docs/`)
- API reference pages for `shesha.core`, `shesha.bio`, and `shesha.sim`
- User guides for unsupervised, supervised, drift, bio, and similarity metrics
- `.readthedocs.yaml` configuration for automated doc builds on RTD

---



## [0.2.14] - 2026-03-31



### Fixed

- `shesha/bio.py`: Moved `anndata` import to the top of the module alongside other imports. Previously the `try/except ImportError` block was placed mid-file between function definitions, causing static analysis tools to misparse the following function's docstring as a floating duplicate string literal.
- `shesha/bio.py`: Eliminated duplicate AnnData extraction logic in `compute_stability` and `compute_magnitude` by extracting two private helpers:
  - `_get_array(adata, mask, layer)` — extracts a dense numpy array from an AnnData slice, handling sparse matrices in one place
  - `_iter_perturbations(adata, perturbation_key, control_label, layer)` — generator yielding `(pert_name, X_ctrl, X_pert)` for each non-control perturbation

---



## [0.2.0] - 2026-03-20

Added the `shesha.sim` similarity module (CKA, debiased CKA, Procrustes, RDM) and two new supervised metrics in `shesha.core` (`class_separation_ratio`, `lda_stability`). Extended `shesha.bio` perturbation stability with whitened and k-NN matched methods.

### Testing

Expanded the test suite with four new test files covering all v0.2.0 features: `test_new_features.py` (supervised metrics and bio methods), `test_similarity.py` (full `shesha.sim` coverage), `test_anndata_integration.py` (AnnData workflows for all three stability methods), and `test_v020_features.py` (edge cases, error handling, and dispatch consistency). CI now runs across Python 3.8–3.12 on Ubuntu, macOS, and Windows via GitHub Actions, with a separate coverage-reporting job.

## [0.1.4] - 2026-02-09



### Added



#### New Module: `shesha.sim`

A dedicated module for representational **similarity** metrics, complementing the **stability** metrics in `shesha.core`. This separation emphasizes the key distinction from the paper: similarity is *extrinsic* (how representations align), while stability is *intrinsic* (how robust a representation's geometry is).

**Similarity Metrics:**

1. `cka_linear(X, Y)` - Standard Centered Kernel Alignment
  - Linear kernel-based similarity metric
  - Invariant to orthogonal transformations and isotropic scaling
  - Fast and numerically stable
  - Range: [0, 1], with 1.0 meaning identical structure
2. `cka_debiased(X, Y)` - Debiased Centered Kernel Alignment
  - Unbiased estimator correcting for finite sample effects
  - More accurate for small sample sizes
  - Uses debiased HSIC estimator from Kornblith et al. (2019)
  - Recommended for n < 100
3. `cka(X, Y, debiased=False)` - Unified CKA interface
  - Convenience function selecting between standard and debiased CKA
  - Single entry point for CKA computation
4. `procrustes_similarity(X, Y, center=True, scale=True)`
  - Orthogonal Procrustes similarity
  - Finds optimal rotation/reflection alignment
  - More sensitive to outliers than CKA
  - Returns 1 - disparity as similarity score
5. `rdm_similarity(X, Y, metric='cosine', method='spearman')`
  - RDM-based similarity using correlation of pairwise distances
  - Same approach as RSA (Representational Similarity Analysis)
  - Supports cosine, correlation, and euclidean distance metrics
  - Supports Spearman (rank-based) and Pearson (linear) correlation



#### Core Module (`shesha.core`)

**New Supervised Stability Metrics:**

1. `class_separation_ratio(X, y, n_bootstrap=50, subsample_frac=0.5, metric='euclidean', seed=None)`
  - Measures ratio of between-class to within-class distances
  - Uses bootstrap subsampling for computational efficiency
  - Related to Fisher's discriminant ratio but operates in distance space
  - Higher values indicate better class separation
  - Useful for transfer learning and model selection
2. `lda_stability(X, y, n_bootstrap=50, subsample_frac=0.5, seed=None)`
  - Measures consistency of linear discriminant direction under resampling
  - Binary classification only (2 classes required)
  - Returns absolute cosine similarity between full and bootstrap discriminant vectors
  - Values near 1 indicate stable discriminant subspace
  - Predicts transfer learning performance (ρ = 0.89-0.96 in paper)
  - Low values suggest overfitting to source domain



#### Bio Module (`shesha.bio`)

**Enhanced Perturbation Stability Methods:**

1. `perturbation_stability_whitened(X_control, X_perturbed, regularization=1e-6, seed=None, max_samples=1000)`
  - Mahalanobis-scaled (whitened) perturbation stability
  - Accounts for feature correlations and covariance structure
  - More robust when features have different scales or are highly correlated
  - Applies whitening transformation: W = V @ diag(1/sqrt(λ)) @ V.T
  - Useful for reducing batch effect sensitivity
2. `perturbation_stability_knn(X_control, X_perturbed, k=50, metric='euclidean', seed=None, max_samples=1000)`
  - k-NN matched control perturbation stability
  - Matches each perturbed cell to k nearest control cells
  - Computes shift relative to local control centroid
  - Reduces sensitivity to population heterogeneity
  - Particularly useful when control population has multiple cell types/states

**AnnData Integration (Scanpy-compatible):**

1. `compute_stability_whitened(adata, perturbation_key, control_label='control', layer=None, ...)`
  - AnnData wrapper for whitened perturbation stability
    - Compatible with scanpy workflows
    - Supports sparse matrices and custom layers
    - Returns dictionary of stability scores for all perturbations
2. `compute_stability_knn(adata, perturbation_key, control_label='control', layer=None, k=50, ...)`
  - AnnData wrapper for k-NN matched stability
    - Compatible with scanpy workflows
    - Supports sparse matrices and custom layers
    - Returns dictionary of stability scores for all perturbations



### Motivation

From the paper: **Stability and similarity are empirically uncorrelated** (ρ ≈ 0.01) and measure fundamentally different properties:

- **Similarity (extrinsic)**: How one representation aligns with another
- **Stability (intrinsic)**: How robust a representation's internal geometry is

Having both in a unified package enables researchers to:

- Reproduce the ρ ≈ 0.01 finding
- Compare stability vs. similarity for model selection
- Identify models with high similarity but low stability (the "geometric tax")
- Perform complete supervised stability analysis
- Conduct robust biological perturbation analysis with better handling of heterogeneous populations and batch effects
- Improve transfer learning prediction capabilities



### Technical Details

- **Backward compatibility**: Added `typing_extensions` support for Python < 3.8 (Literal import)
- **Performance**: All new functions use efficient bootstrap subsampling
- **Testing**: Comprehensive test suite with 15+ tests in `tests/test_similarity.py`, `tests/test_new_features.py`, and `tests/test_anndata_integration.py`
- **Dependencies**: NumPy + SciPy only (no additional dependencies for core functionality)
- All implementations ported from the paper's experiment code (drift/, distinction/, transfer_learning/, crispr/)



### References

- Raju, P. C. (2026). "Geometric Stability: The Missing Axis of Representations." arXiv:2601.09173
- Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of neural network representations revisited. ICML 2019.
- Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. Psychometrika

---



## [0.1.32] - 2026-01-12



### Initial Release

- Core unsupervised metrics: `feature_split`, `sample_split`, `anchor_stability`
- Supervised metrics: `variance_ratio`, `supervised_alignment`
- Drift metrics: `rdm_similarity`, `rdm_drift`
- Bio module: `perturbation_stability`, `perturbation_effect_size`
- AnnData integration via `compute_stability`, `compute_magnitude`

