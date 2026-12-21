"""
Tests for shesha.diagnostic_report and DiagnosticReport.
"""

import json

import numpy as np
import pandas as pd
import pytest

import shesha
import shesha.report as report_mod


def _structured_data(n_samples=70, n_latent=4, n_features=24, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_samples, n_latent))
    W = rng.standard_normal((n_latent, n_features))
    return Z @ W + 0.1 * rng.standard_normal((n_samples, n_features))


class TestDiagnosticReportExports:
    def test_exported_from_top_level_and_submodule(self):
        assert shesha.diagnostic_report is report_mod.diagnostic_report
        assert shesha.DiagnosticReport is report_mod.DiagnosticReport
        assert "diagnostic_report" in shesha.__all__
        assert "DiagnosticReport" in shesha.__all__
        assert "report" in shesha.__all__
        assert len(report_mod.AVAILABLE_METHODS) >= 12


class TestDiagnosticReportDefaultAndAdaptive:
    def test_default_unsupervised_suite_and_properties(self):
        X = _structured_data(seed=1)
        rep = shesha.diagnostic_report(
            X,
            n_splits=8,
            n_rotations=4,
            n_permutations=10,
            seed=0,
        )
        assert isinstance(rep, shesha.DiagnosticReport)
        assert rep.methods == (
            "feature_split",
            "spectral_profile",
            "rotation_profile",
            "feature_permutation_null",
        )
        assert rep.skipped == {}
        assert isinstance(rep.feature_split, shesha.StabilityResult)
        assert isinstance(rep.spectral_profile, shesha.SpectralProfile)
        assert isinstance(rep.rotation_profile, shesha.RotationProfile)
        assert isinstance(rep.feature_permutation_null, shesha.PermutationNullResult)
        assert rep.subsample_convergence is None
        assert "feature_split" in rep and "variance_ratio" not in rep
        assert rep["feature_split"] == rep.feature_split

        # Structured low-rank data should show high stability & significant excess over null.
        assert rep.feature_split.estimate > 0.6
        assert rep.spectral_profile.participation_ratio < 8.0
        assert rep.feature_permutation_null.p_value < 0.15

    def test_adaptive_supervised_binary_and_multiclass(self):
        rng = np.random.default_rng(2)
        X = rng.standard_normal((60, 12))
        y_bin = np.repeat([0, 1], 30)
        X_bin = X.copy()
        X_bin[y_bin == 1] += 2.0

        rep_bin = shesha.diagnostic_report(X_bin, y=y_bin, methods="fast", n_splits=6, seed=0)
        assert rep_bin.methods == (
            "feature_split",
            "spectral_profile",
            "variance_ratio",
            "supervised_alignment",
            "class_separation_ratio",
            "lda_stability",
        )
        assert rep_bin.skipped == {}
        assert rep_bin["variance_ratio"].estimate > 0.4
        assert rep_bin["lda_stability"].estimate > 0.6

        y_multi = np.repeat([0, 1, 2], 20)
        rep_multi = shesha.diagnostic_report(X, y=y_multi, methods="fast", n_splits=6, seed=0)
        assert "lda_stability" not in rep_multi
        assert "lda_stability" in rep_multi.skipped
        assert "2 classes" in rep_multi.skipped["lda_stability"]
        assert "variance_ratio" in rep_multi
        assert "supervised_alignment" in rep_multi
        assert "class_separation_ratio" in rep_multi

    def test_adaptive_paired_same_and_different_widths(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((60, 14))
        Q = np.linalg.qr(rng.standard_normal((14, 14)))[0]
        Y_same = X @ Q + 0.1 * rng.standard_normal((60, 14))
        Y_diff = X @ rng.standard_normal((14, 9)) + 0.1 * rng.standard_normal((60, 9))

        rep_same = shesha.diagnostic_report(X, Y=Y_same, methods="fast", n_splits=6, seed=0)
        assert rep_same.methods == (
            "feature_split",
            "spectral_profile",
            "rdm_similarity",
            "rdm_drift",
            "cka_linear",
            "cka_debiased",
            "procrustes_similarity",
        )
        assert rep_same.skipped == {}
        assert rep_same["procrustes_similarity"].estimate > 0.9
        assert rep_same["cka_linear"].estimate > 0.9
        assert rep_same["rdm_drift"].estimate == pytest.approx(
            1.0 - rep_same["rdm_similarity"].estimate, abs=1e-12
        )

        rep_diff = shesha.diagnostic_report(X, Y=Y_diff, methods="fast", n_splits=6, seed=0)
        assert "procrustes_similarity" not in rep_diff
        assert "procrustes_similarity" in rep_diff.skipped
        assert "identical shapes" in rep_diff.skipped["procrustes_similarity"]
        assert "cka_linear" in rep_diff and "rdm_similarity" in rep_diff

    def test_full_three_way_adaptive_mode(self):
        rng = np.random.default_rng(4)
        X = rng.standard_normal((60, 10))
        y = np.repeat([0, 1], 30)
        X[y == 1] += 1.5
        Y = X + 0.2 * rng.standard_normal((60, 10))

        rep = shesha.diagnostic_report(X, y=y, Y=Y, methods="fast", n_splits=6, seed=1)
        expected = {
            "feature_split",
            "spectral_profile",
            "variance_ratio",
            "supervised_alignment",
            "class_separation_ratio",
            "lda_stability",
            "rdm_similarity",
            "rdm_drift",
            "cka_linear",
            "cka_debiased",
            "procrustes_similarity",
        }
        assert set(rep.methods) == expected
        assert rep.skipped == {}

    def test_presets_and_include_convergence(self):
        X = _structured_data(n_samples=60, n_features=16, seed=5)
        rep_all = shesha.diagnostic_report(
            X,
            methods="all",
            n_splits=6,
            n_rotations=3,
            n_permutations=5,
            n_convergence_resamples=6,
            seed=0,
        )
        assert "subsample_convergence" in rep_all
        assert isinstance(rep_all.subsample_convergence, shesha.SubsampleDiagnostic)

        rep_fast_conv = shesha.diagnostic_report(
            X,
            methods="fast",
            include_convergence=True,
            n_splits=6,
            n_convergence_resamples=6,
            seed=0,
        )
        assert rep_fast_conv.methods == (
            "feature_split",
            "spectral_profile",
            "subsample_convergence",
        )


class TestDiagnosticReportMethodsAndOverrides:
    def test_explicit_methods_order_deduplication_and_single_string(self):
        rng = np.random.default_rng(6)
        X = rng.standard_normal((50, 12))
        Y = X + 0.3 * rng.standard_normal((50, 12))

        rep = shesha.diagnostic_report(
            X,
            Y=Y,
            methods=["cka_linear", "participation_ratio", "replicate_stability", "cka_linear"],
            seed=0,
        )
        assert rep.methods == ("cka_linear", "participation_ratio", "replicate_stability")
        assert isinstance(rep["participation_ratio"], shesha.StabilityResult)
        assert isinstance(rep["replicate_stability"], shesha.StabilityResult)

        single = shesha.diagnostic_report(X, methods="spectral_profile")
        assert single.methods == ("spectral_profile",)

    def test_method_kwargs_overrides(self):
        rng = np.random.default_rng(7)
        X = rng.standard_normal((60, 16))
        Y = X + 0.3 * rng.standard_normal((60, 16))
        y = np.repeat([0, 1], 30)

        rep = shesha.diagnostic_report(
            X,
            y=y,
            Y=Y,
            methods=("spectral_profile", "rdm_similarity", "class_separation_ratio"),
            method_kwargs={
                "spectral_profile": {"top_k": (1, 3), "variance_thresholds": (0.80,)},
                "rdm_similarity": {"method": "pearson", "metric": "euclidean"},
                "class_separation_ratio": {"metric": "cosine", "n_bootstrap": 5},
            },
            seed=0,
        )
        assert list(rep.spectral_profile.top_k_variance_ratio.keys()) == [1, 3]
        assert list(rep.spectral_profile.n_components_for_variance.keys()) == [0.80]
        assert rep["rdm_similarity"].metadata["method"] == "pearson"
        assert rep["rdm_similarity"].metadata["metric"] == "euclidean"
        assert rep["class_separation_ratio"].metadata["metric"] == "cosine"

    def test_bootstrap_ci_populated_across_stability_results(self):
        rng = np.random.default_rng(8)
        X = rng.standard_normal((60, 12))
        Y = X + 0.3 * rng.standard_normal((60, 12))

        rep = shesha.diagnostic_report(
            X,
            Y=Y,
            methods=("feature_split", "spectral_profile", "cka_linear"),
            n_splits=6,
            n_bootstrap_ci=15,
            ci=0.90,
            seed=0,
        )
        assert rep["feature_split"].n_bootstraps == 15
        assert rep["feature_split"].ci_level == 0.90
        assert rep["cka_linear"].n_bootstraps == 15
        assert rep["cka_linear"].data_ci_low <= rep["cka_linear"].data_ci_high

        df = rep.to_dataframe()
        cka_row = df[df["method"] == "cka_linear"].iloc[0]
        assert np.isfinite(cka_row["ci_low"]) and np.isfinite(cka_row["ci_high"])
        assert "[" in rep.summary()


class TestDiagnosticReportOutputsAndReproducibility:
    def test_summary_dataframe_dict_and_json_serialization(self):
        rng = np.random.default_rng(9)
        X = _structured_data(n_samples=60, n_features=16, seed=9)
        y = np.repeat([0, 1, 2], 20)
        Y = rng.standard_normal((60, 10))

        rep = shesha.diagnostic_report(
            X,
            y=y,
            Y=Y,
            include_convergence=True,
            n_splits=6,
            n_rotations=3,
            n_permutations=5,
            n_convergence_resamples=6,
            seed=42,
        )
        text = rep.summary()
        assert str(rep) == text
        assert "Shesha Diagnostic Report (X: 60x16, y: 3 classes, Y: 60x10)" in text
        assert "Unsupervised:" in text
        assert "Supervised:" in text
        assert "Paired / Comparison:" in text
        assert "Skipped:" in text
        assert "lda_stability" in text
        assert "procrustes_similarity" in text

        df = rep.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == [
            "category",
            "method",
            "metric",
            "value",
            "ci_low",
            "ci_high",
            "se_or_sd",
            "detail",
        ]
        assert set(df["method"]) == set(rep.methods)
        assert set(df["category"]) == {"unsupervised", "supervised", "paired"}

        payload = json.loads(json.dumps(rep.to_dict()))
        assert payload["methods"] == list(rep.methods)
        assert set(payload["results"].keys()) == set(rep.methods)
        assert payload["skipped"] == rep.skipped
        assert payload["metadata"]["estimator"] == "diagnostic_report"

    def test_determinism_dataframe_inputs_and_verbose(self, capsys):
        rng = np.random.default_rng(10)
        X = _structured_data(n_samples=50, n_features=16, seed=10)
        y = np.repeat([0, 1], 25)
        Y = X + 0.4 * rng.standard_normal((50, 16))

        df_x = pd.DataFrame(X, index=[f"a_{i}" for i in range(50)])
        s_y = pd.Series(y, index=df_x.index)
        df_y = pd.DataFrame(Y, index=[f"b_{i}" for i in range(50)])

        r1 = shesha.diagnostic_report(
            X, y=y, Y=Y, n_splits=6, n_rotations=3, n_permutations=5, seed=7
        )
        r2 = shesha.diagnostic_report(
            df_x, y=s_y, Y=df_y, n_splits=6, n_rotations=3, n_permutations=5, seed=7, verbose=True
        )
        out = capsys.readouterr().out
        assert r1 == r2
        assert "[report] (1/" in out and "feature_split done" in out

        r3 = shesha.diagnostic_report(
            X, y=y, Y=Y, n_splits=6, n_rotations=3, n_permutations=5, seed=8
        )
        assert r1 != r3

    def test_small_and_degenerate_inputs_aggregate_warnings(self):
        small = np.ones((3, 6))
        rep = shesha.diagnostic_report(small, n_splits=4, n_rotations=2, n_permutations=3, seed=0)
        assert np.isnan(rep.feature_split.estimate)
        assert np.isnan(rep.spectral_profile.participation_ratio)
        assert np.isnan(rep.rotation_profile.observed)
        assert np.isnan(rep.feature_permutation_null.observed)
        assert any(w.startswith("[feature_split] ") for w in rep.warnings)
        assert any(w.startswith("[spectral_profile] ") for w in rep.warnings)
        assert any(w.startswith("[rotation_profile] ") for w in rep.warnings)
        assert any(w.startswith("[feature_permutation_null] ") for w in rep.warnings)
        assert "Warnings (" in rep.summary()
        assert rep == shesha.diagnostic_report(
            small, n_splits=4, n_rotations=2, n_permutations=3, seed=0
        )
        json.dumps(rep.to_dict())

    def test_max_samples_none_with_supervised_alignment(self):
        rng = np.random.default_rng(11)
        X = rng.standard_normal((40, 8))
        y = np.repeat([0, 1], 20)
        rep = shesha.diagnostic_report(
            X, y=y, methods=("supervised_alignment",), max_samples=None, seed=np.int64(0)
        )
        assert np.isfinite(rep["supervised_alignment"].estimate)
        assert json.loads(json.dumps(rep.to_dict()))["metadata"]["seed"] == 0

    def test_nan_policy_propagate_with_zero_row(self):
        rng = np.random.default_rng(14)
        X = rng.standard_normal((40, 10))
        X[0] = 0.0
        rep = shesha.diagnostic_report(
            X, methods="fast", n_splits=5, nan_policy="propagate", seed=0
        )
        assert np.isnan(rep.feature_split.estimate)
        assert np.isfinite(rep.spectral_profile.participation_ratio)
        assert any(w.startswith("[feature_split] ") for w in rep.warnings)


class TestDiagnosticReportValidation:
    def test_invalid_methods_and_missing_inputs(self):
        rng = np.random.default_rng(12)
        X = rng.standard_normal((40, 10))
        Y_diff = rng.standard_normal((40, 6))
        y_multi = np.repeat([0, 1, 2, 3], 10)

        with pytest.raises(ValueError, match="Unknown method"):
            shesha.diagnostic_report(X, methods=["not_a_metric"])
        with pytest.raises(ValueError, match="deprecated"):
            shesha.diagnostic_report(X, methods=["sample_split"])
        with pytest.raises(ValueError, match="deprecated"):
            shesha.diagnostic_report(X, methods=["anchor_stability"])
        with pytest.raises(ValueError, match="must not be empty"):
            shesha.diagnostic_report(X, methods=[])
        with pytest.raises(ValueError, match="preset name or sequence"):
            shesha.diagnostic_report(X, methods=123)
        with pytest.raises(ValueError, match="Method names must be strings"):
            shesha.diagnostic_report(X, methods=[123])
        with pytest.raises(ValueError, match="requires labels 'y'"):
            shesha.diagnostic_report(X, methods=["variance_ratio"])
        with pytest.raises(ValueError, match="requires comparison matrix 'Y'"):
            shesha.diagnostic_report(X, methods=["cka_linear"])
        with pytest.raises(ValueError, match="exactly 2 classes"):
            shesha.diagnostic_report(X, y=y_multi, methods=["lda_stability"])
        with pytest.raises(ValueError, match="same shape"):
            shesha.diagnostic_report(X, Y=Y_diff, methods=["procrustes_similarity"])

    def test_invalid_options_and_method_kwargs(self):
        rng = np.random.default_rng(13)
        X = rng.standard_normal((30, 8))

        with pytest.raises(ValueError, match="include_convergence must be a boolean"):
            shesha.diagnostic_report(X, include_convergence=1)
        with pytest.raises(ValueError, match="n_splits"):
            shesha.diagnostic_report(X, n_splits=0)
        with pytest.raises(ValueError, match="n_rotations"):
            shesha.diagnostic_report(X, n_rotations=0)
        with pytest.raises(ValueError, match="n_permutations"):
            shesha.diagnostic_report(X, n_permutations=0)
        with pytest.raises(ValueError, match="n_convergence_resamples"):
            shesha.diagnostic_report(X, n_convergence_resamples=1)
        with pytest.raises(ValueError, match="Unknown metric"):
            shesha.diagnostic_report(X, metric="euclidean")
        with pytest.raises(ValueError, match="seed"):
            shesha.diagnostic_report(X, seed=-1)
        with pytest.raises(ValueError, match="seed"):
            shesha.diagnostic_report(X, seed=True)
        with pytest.raises(ValueError, match="method_kwargs must be a dict"):
            shesha.diagnostic_report(X, method_kwargs=["bad"])
        with pytest.raises(ValueError, match="Unknown method in method_kwargs"):
            shesha.diagnostic_report(X, method_kwargs={"bogus": {}})
        with pytest.raises(ValueError, match="must be a dict"):
            shesha.diagnostic_report(X, method_kwargs={"feature_split": "bad"})
        with pytest.raises(ValueError, match="cannot override 'return_type'"):
            shesha.diagnostic_report(X, method_kwargs={"feature_split": {"return_type": "float"}})
        with pytest.raises(ValueError, match="same number of samples"):
            shesha.diagnostic_report(X, Y=rng.standard_normal((20, 8)))
        with pytest.raises(ValueError, match="must match number of samples"):
            shesha.diagnostic_report(X, y=np.zeros(20))
