"""
Sampling calibration: duplicate-free data intervals and the M/N diagnostic.
"""

import json

import numpy as np
import pytest

import shesha
from shesha import bio, sim
from shesha._resample import (
    draw_subsample,
    jackknife_scale,
    reflected_interval,
    subsample_size,
)


def _latent_pair(n, seed, d=30, k=5):
    model = np.random.default_rng(0)
    A = model.standard_normal((k, d))
    B = A @ np.linalg.qr(model.standard_normal((d, d)))[0] + 0.7 * model.standard_normal((k, d))
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, k))
    return Z @ A + rng.standard_normal((n, d)), Z @ B + rng.standard_normal((n, d))


class TestHalfSampleEngine:
    def test_paired_rows_are_distinct_and_shared(self):
        rng = np.random.default_rng(0)
        rows = draw_subsample(rng, [21, 21], 0.5, "paired")
        assert rows[0] is rows[1]
        assert rows[0].size == 10 and np.unique(rows[0]).size == 10

    def test_stratified_rows_keep_each_class(self):
        y = np.repeat([0, 1, 2], [10, 6, 4])
        rows = draw_subsample(np.random.default_rng(1), [20, 20], 0.5, "paired", y)[0]
        assert np.bincount(y[rows]).tolist() == [5, 3, 2]
        assert subsample_size([20, 20], 0.5, "paired", y) == (10, 20)

    def test_independent_rows_per_population(self):
        rows = draw_subsample(np.random.default_rng(2), [30, 11], 0.5, "independent")
        assert [r.size for r in rows] == [15, 5]
        assert subsample_size([30, 11], 0.5, "independent") == (20, 41)

    def test_reflected_interval_formula(self):
        scores = np.linspace(0.4, 0.8, 101)
        low, high = reflected_interval(0.5, scores, 0.9, 1.0)
        q_low, q_high = np.percentile(scores, [5, 95])
        assert low == pytest.approx(0.5 - (q_high - 0.5))
        assert high == pytest.approx(0.5 - (q_low - 0.5))
        assert reflected_interval(0.5, scores, 0.9, 1.0, bounds=(0.3, 1.0))[0] == 0.3
        assert np.isnan(reflected_interval(np.nan, scores, 0.9, 1.0)[0])
        assert jackknife_scale(50, 100) == 1.0

    def test_metrics_never_see_repeated_rows(self, monkeypatch):
        seen = []
        original = sim.cka_linear

        def recording(X, Y, **kwargs):
            if "return_type" not in kwargs:
                seen.append(np.unique(X, axis=0).shape[0] == X.shape[0])
            return original(X, Y, **kwargs)

        monkeypatch.setattr(sim, "cka_linear", recording)
        X, Y = _latent_pair(40, 0)
        result = sim.cka_linear(X, Y, n_bootstrap_ci=20, seed=0, return_type="result")
        assert result.n_bootstraps == 20
        assert len(seen) == 21 and all(seen)

    @pytest.mark.parametrize(
        "func, args, unit",
        [
            (sim.procrustes_similarity, "paired", "paired rows"),
            (shesha.variance_ratio, "labeled", "stratified by label"),
            (bio.perturbation_effect_size, "populations", "independent"),
        ],
    )
    def test_result_metadata_records_method(self, func, args, unit):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((40, 6))
        data = {
            "paired": (X, X + 0.1 * rng.standard_normal((40, 6))),
            "labeled": (X, np.repeat([0, 1], 20)),
            "populations": (X, X[:30] + 1.0),
        }[args]
        result = func(*data, n_bootstrap_ci=10, seed=0, return_type="result")
        assert result.metadata["interval_method"].startswith("half-sample")
        assert unit in result.metadata["bootstrap_unit"]
        assert result.metadata["subsample_size"] == (35 if args == "populations" else 20)


class TestIntervalCalibration:
    """Small Monte Carlo checks against population values known in closed form."""

    def test_debiased_cka_interval_not_inflated_by_duplicates(self):
        # Independent inputs: population CKA is 0. Repeated rows act as
        # diagonal Gram terms, so the legacy percentile bootstrap sits above 0.
        legacy_low, new_cover = [], []
        for rep in range(12):
            rng = np.random.default_rng(rep)
            X, Y = rng.standard_normal((40, 20)), rng.standard_normal((40, 20))
            boot = sim.cka_debiased(X, Y, n_bootstrap_ci=60, seed=rep)
            result = sim.cka_debiased(X, Y, n_bootstrap_ci=60, seed=rep, return_type="result")
            legacy_low.append(boot["ci_low"])
            new_cover.append(result.data_ci_low <= 0.0 <= result.data_ci_high)
        assert np.mean(np.asarray(legacy_low) > 0.0) >= 0.75
        assert np.mean(new_cover) >= 0.75

    def test_cka_interval_centered_closer_to_truth(self):
        d, k = 30, 5
        model = np.random.default_rng(0)
        A = model.standard_normal((k, d))
        B = A @ np.linalg.qr(model.standard_normal((d, d)))[0]
        B = B + 0.7 * model.standard_normal((k, d))
        Sxx, Syy, Sxy = A.T @ A + np.eye(d), B.T @ B + np.eye(d), A.T @ B
        truth = np.linalg.norm(Sxy) ** 2 / (np.linalg.norm(Sxx) * np.linalg.norm(Syy))
        legacy, new = [], []
        for rep in range(15):
            X, Y = _latent_pair(60, 100 + rep)
            boot = sim.cka_linear(X, Y, n_bootstrap_ci=60, seed=rep)
            result = sim.cka_linear(X, Y, n_bootstrap_ci=60, seed=rep, return_type="result")
            legacy.append((boot["ci_low"] + boot["ci_high"]) / 2 - truth)
            new.append((result.data_ci_low + result.data_ci_high) / 2 - truth)
        assert np.mean(legacy) > 0
        assert abs(np.mean(new)) < 0.5 * np.mean(legacy)


class TestSubsampleConvergence:
    def test_procrustes_bias_flagged_as_slow(self):
        X, Y = _latent_pair(120, 1)
        diag = shesha.subsample_convergence(
            sim.procrustes_similarity, X, Y, n_resamples=40, resample_seed=0
        )
        assert not diag.converged
        assert diag.first_order_bias > 0 and diag.bias_to_se > 0.5
        assert diag.bias_rate < 0.75
        assert any("slower than 1/n" in note for note in diag.warnings)

    def test_regular_estimator_converges(self):
        rng = np.random.default_rng(3)
        y = np.repeat([0, 1, 2], 100)
        X = rng.standard_normal((300, 10))
        X[y == 1] += 1.0
        X[y == 2] -= 1.0
        diag = shesha.subsample_convergence(
            shesha.variance_ratio, X, y, stratify=y, n_resamples=60, resample_seed=0
        )
        assert diag.converged, diag.warnings
        assert diag.subsample_sizes == (75, 150, 225)
        assert diag.monte_carlo_se == 0.0 and diag.mc_to_se == 0.0
        assert 0.0 < diag.standard_error < 0.05

    def test_feature_split_monte_carlo_error_flagged(self):
        rng = np.random.default_rng(4)
        X = rng.standard_normal((80, 6)) @ rng.standard_normal((6, 64))
        X = X + rng.standard_normal((80, 64))
        few = shesha.subsample_convergence(
            shesha.feature_split, X, seed=0, n_splits=5, n_resamples=20
        )
        assert few.mc_to_se > 1.0
        assert any("increase n_splits" in note for note in few.warnings)
        assert any("unreliable below 10 splits" in note for note in few.warnings)
        many = shesha.subsample_convergence(
            shesha.feature_split, X, seed=0, n_splits=200, n_resamples=20
        )
        assert many.mc_to_se < 0.5 * few.mc_to_se

    def test_independent_populations_and_serialization(self):
        rng = np.random.default_rng(5)
        X_ctrl = rng.standard_normal((80, 10))
        X_pert = rng.standard_normal((60, 10)) + 0.5
        diag = shesha.subsample_convergence(
            bio.perturbation_effect_size,
            X_ctrl,
            X_pert,
            resample="independent",
            n_resamples=20,
            resample_seed=1,
        )
        assert diag.n_samples == 140
        assert diag.subsample_sizes == (35, 70, 105)
        again = shesha.subsample_convergence(
            bio.perturbation_effect_size,
            X_ctrl,
            X_pert,
            resample="independent",
            n_resamples=20,
            resample_seed=1,
        )
        assert diag == again
        payload = json.loads(json.dumps(diag.to_dict()))
        assert payload["metadata"]["metric"] == "perturbation_effect_size"

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"fractions": (0.5, 1.0)}, "fractions"),
            ({"fractions": ()}, "fractions"),
            ({"n_resamples": 1}, "n_resamples"),
            ({"resample": "bootstrap"}, "resample"),
            ({"stratify": np.zeros(5)}, "stratify"),
            ({"n_bootstrap_ci": 10}, "n_bootstrap_ci"),
        ],
    )
    def test_invalid_options(self, kwargs, match):
        X, Y = _latent_pair(30, 0)
        with pytest.raises(ValueError, match=match):
            shesha.subsample_convergence(sim.cka_linear, X, Y, **kwargs)

    def test_paired_inputs_must_align(self):
        X, Y = _latent_pair(30, 0)
        with pytest.raises(ValueError, match="same number of rows"):
            shesha.subsample_convergence(sim.cka_linear, X, Y[:20])
