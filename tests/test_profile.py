"""
Tests for spectral_profile, rotation_profile, and feature_permutation_null.
"""

import json

import numpy as np
import pandas as pd
import pytest

import shesha
from shesha.profile import _permute_columns, _random_orthogonal


def _redundant_latent(n_samples=100, n_latent=4, n_features=40, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_latent)) @ rng.standard_normal((n_latent, n_features))


# =============================================================================
# Spectral Profile
# =============================================================================


class TestSpectralProfile:
    def test_matches_participation_ratio_and_ordering(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((160, 20)) * np.linspace(0.2, 4.0, 20)
        prof = shesha.spectral_profile(X)
        assert isinstance(prof, shesha.SpectralProfile)
        assert prof.participation_ratio == pytest.approx(shesha.participation_ratio(X), rel=1e-12)
        assert (
            1.0
            <= prof.participation_ratio
            <= prof.effective_dimension
            <= prof.effective_rank
            <= prof.rank
            <= prof.max_rank
        )
        assert sum(prof.explained_variance_ratio) == pytest.approx(1.0, abs=1e-12)
        assert prof.top1_variance_ratio == pytest.approx(prof.explained_variance_ratio[0])
        assert prof.top_k_variance_ratio[1] == pytest.approx(prof.top1_variance_ratio)
        assert prof.top_k_variance_ratio[5] >= prof.top_k_variance_ratio[1]
        assert prof.top_k_variance_ratio[10] >= prof.top_k_variance_ratio[5]
        assert 1 <= prof.n_components_for_variance[0.90] <= prof.n_components_for_variance[0.95]

    def test_known_k_equal_orthogonal_directions(self):
        rng = np.random.default_rng(1)
        Q = _random_orthogonal(20, rng)
        Z = rng.standard_normal((300, 5))
        Z -= Z.mean(axis=0)
        Z = np.linalg.qr(Z)[0]
        X = Z @ Q[:5]
        prof = shesha.spectral_profile(X, top_k=(1, 3, 5, 10), variance_thresholds=(0.6, 1.0))
        assert prof.participation_ratio == pytest.approx(5.0, rel=1e-8)
        assert prof.effective_dimension == pytest.approx(5.0, rel=1e-8)
        assert prof.effective_rank == pytest.approx(5.0, rel=1e-8)
        assert prof.rank == 5
        assert prof.top1_variance_ratio == pytest.approx(0.2, rel=1e-8)
        assert prof.top_k_variance_ratio[3] == pytest.approx(0.6, rel=1e-8)
        assert prof.top_k_variance_ratio[5] == pytest.approx(1.0, rel=1e-8)
        assert prof.top_k_variance_ratio[10] == pytest.approx(1.0, rel=1e-8)
        assert prof.n_components_for_variance[0.6] == 3
        assert prof.n_components_for_variance[1.0] == 5

    def test_rank_one_spectrum(self):
        rng = np.random.default_rng(2)
        X = np.outer(rng.standard_normal(80), rng.standard_normal(24))
        prof = shesha.spectral_profile(X)
        assert prof.participation_ratio == pytest.approx(1.0, rel=1e-10)
        assert prof.effective_dimension == pytest.approx(1.0, rel=1e-10)
        assert prof.effective_rank == pytest.approx(1.0, rel=1e-10)
        assert prof.rank == 1
        assert prof.top1_variance_ratio == pytest.approx(1.0, rel=1e-10)
        assert prof.n_components_for_variance[0.95] == 1

    def test_rotation_scale_and_translation_invariance(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((120, 12)) * np.arange(1, 13)
        Q = _random_orthogonal(12, rng)
        base = shesha.spectral_profile(X)
        transformed = shesha.spectral_profile(3.5 * (X @ Q) - 7.0)
        assert transformed.participation_ratio == pytest.approx(base.participation_ratio, rel=1e-9)
        assert transformed.effective_dimension == pytest.approx(base.effective_dimension, rel=1e-9)
        assert transformed.effective_rank == pytest.approx(base.effective_rank, rel=1e-9)
        assert transformed.top1_variance_ratio == pytest.approx(base.top1_variance_ratio, rel=1e-9)

    def test_center_false_reflects_mean_shift(self):
        X = np.random.default_rng(4).standard_normal((100, 8)) + 12.0
        centered = shesha.spectral_profile(X, center=True)
        uncentered = shesha.spectral_profile(X, center=False)
        assert uncentered.top1_variance_ratio > centered.top1_variance_ratio
        assert uncentered.effective_dimension < centered.effective_dimension
        assert uncentered.effective_rank < centered.effective_rank

    @pytest.mark.parametrize(
        "X",
        [np.zeros((10, 5)), np.full((10, 5), 2.5), np.ones((1, 5))],
        ids=["zeros", "constant", "single_row"],
    )
    def test_undefined_inputs_return_nan_profile_with_warning(self, X):
        prof = shesha.spectral_profile(X)
        assert np.isnan(prof.participation_ratio)
        assert np.isnan(prof.effective_dimension)
        assert np.isnan(prof.effective_rank)
        assert np.isnan(prof.top1_variance_ratio)
        assert prof.rank == 0
        assert prof.warnings
        # NaN-aware equality and JSON serialization
        assert prof == shesha.spectral_profile(X)
        json.dumps(prof.to_dict())

    def test_validation_and_dataframe_input(self):
        X = np.random.default_rng(5).standard_normal((50, 8))
        df = pd.DataFrame(X, columns=[f"c{i}" for i in range(8)])
        assert shesha.spectral_profile(df) == shesha.spectral_profile(X)
        json.dumps(shesha.spectral_profile(X).to_dict())

        with pytest.raises(ValueError, match="top_k"):
            shesha.spectral_profile(X, top_k=(0,))
        with pytest.raises(ValueError, match="variance_thresholds"):
            shesha.spectral_profile(X, variance_thresholds=(1.5,))
        with pytest.raises(ValueError, match="center must be a boolean"):
            shesha.spectral_profile(X, center=1)


# =============================================================================
# Rotation Profile
# =============================================================================


class TestRotationProfile:
    @pytest.mark.filterwarnings("ignore:Omitted .* undefined distance pair:UserWarning")
    def test_axis_aligned_representation_increases_under_rotation(self):
        rng = np.random.default_rng(10)
        X = np.zeros((90, 40))
        X[:, :4] = rng.standard_normal((90, 4))
        prof = shesha.rotation_profile(X, n_rotations=10, n_splits=15, seed=0, nan_policy="omit")
        assert isinstance(prof, shesha.RotationProfile)
        assert prof.n_valid_rotations == 10
        assert prof.rotated_mean - prof.observed > 0.4
        assert prof.delta < -0.4
        assert prof.z_score < -3.0
        assert prof.rotated_ci_low <= prof.rotated_mean <= prof.rotated_ci_high

    def test_isotropic_representation_is_basis_typical(self):
        X = _redundant_latent(n_samples=90, n_latent=5, n_features=40, seed=11)
        prof = shesha.rotation_profile(X, n_rotations=12, n_splits=20, seed=1)
        assert prof.observed > 0.6
        assert prof.rotated_mean > 0.6
        assert abs(prof.delta) < 0.15

    def test_rotated_distribution_invariant_to_pre_rotation(self):
        X = _redundant_latent(n_samples=80, n_latent=4, n_features=24, seed=12)
        Q = _random_orthogonal(24, np.random.default_rng(99))
        p1 = shesha.rotation_profile(X, n_rotations=12, n_splits=15, seed=2)
        p2 = shesha.rotation_profile(X @ Q, n_rotations=12, n_splits=15, seed=3)
        assert p1.rotated_mean == pytest.approx(p2.rotated_mean, abs=0.08)

    def test_determinism_serialization_dataframe_and_verbose(self, capsys):
        X = _redundant_latent(n_samples=60, n_latent=4, n_features=20, seed=13)
        df = pd.DataFrame(X)
        p1 = shesha.rotation_profile(X, n_rotations=6, n_splits=10, seed=4)
        p2 = shesha.rotation_profile(df, n_rotations=6, n_splits=10, seed=4, verbose=True)
        out = capsys.readouterr().out
        assert p1 == p2
        assert "[rotation]" in out and "6/6 (100%)" in out
        payload = json.loads(json.dumps(p1.to_dict()))
        assert payload["metadata"]["estimator"] == "rotation_profile"
        assert len(payload["rotated_scores"]) == 6

    def test_small_input_and_validation(self):
        small = shesha.rotation_profile(np.ones((3, 6)), n_rotations=4, n_splits=4, seed=0)
        assert np.isnan(small.observed) and np.isnan(small.rotated_mean)
        assert small.n_valid_rotations == 0 and small.warnings
        assert small == shesha.rotation_profile(np.ones((3, 6)), n_rotations=4, n_splits=4, seed=0)

        X = np.random.default_rng(0).standard_normal((20, 8))
        with pytest.raises(ValueError, match="n_rotations"):
            shesha.rotation_profile(X, n_rotations=0)
        with pytest.raises(ValueError, match="Unknown metric"):
            shesha.rotation_profile(X, metric="euclidean")
        with pytest.raises(ValueError, match="verbose"):
            shesha.rotation_profile(X, verbose="yes")

    def test_haar_orthogonal_helper_properties(self):
        Q = _random_orthogonal(16, np.random.default_rng(7))
        np.testing.assert_allclose(Q.T @ Q, np.eye(16), atol=1e-12)

    def test_max_samples_and_nan_propagate(self):
        X = _redundant_latent(n_samples=60, n_latent=4, n_features=16, seed=14)
        sub = shesha.rotation_profile(X, n_rotations=4, n_splits=6, max_samples=25, seed=0)
        assert sub.metadata["n_samples_used"] == 25
        assert sub.n_valid_rotations == 4

        X_zero = X.copy()
        X_zero[0] = 0.0
        prop = shesha.rotation_profile(
            X_zero, n_rotations=3, n_splits=5, seed=0, nan_policy="propagate"
        )
        assert np.isnan(prop.observed) and np.isnan(prop.delta)
        assert prop.n_valid_rotations == 0 and prop.warnings


# =============================================================================
# Feature Permutation Null
# =============================================================================


class TestFeaturePermutationNull:
    def test_permute_columns_preserves_marginals_and_destroys_correlation(self):
        X = _redundant_latent(n_samples=120, n_latent=3, n_features=12, seed=20)
        X_null = _permute_columns(X, np.random.default_rng(0))
        for j in range(X.shape[1]):
            np.testing.assert_array_equal(np.sort(X_null[:, j]), np.sort(X[:, j]))
        # Original has strong cross-feature correlations; permuted should not.
        corr_orig = np.corrcoef(X, rowvar=False)
        corr_null = np.corrcoef(X_null, rowvar=False)
        off = ~np.eye(X.shape[1], dtype=bool)
        assert np.mean(np.abs(corr_orig[off])) > 0.4
        assert np.mean(np.abs(corr_null[off])) < 0.15

    def test_structured_representation_exceeds_null(self):
        X = _redundant_latent(n_samples=80, n_latent=4, n_features=32, seed=21)
        res = shesha.feature_permutation_null(X, n_permutations=25, n_splits=12, seed=0)
        assert isinstance(res, shesha.PermutationNullResult)
        assert res.n_valid_permutations == 25
        assert res.observed > 0.6
        assert abs(res.null_mean) < 0.1
        assert res.excess > 0.5
        assert res.z_score > 5.0
        assert res.p_value == pytest.approx(1.0 / 26.0)
        assert res.null_ci_low <= res.null_mean <= res.null_ci_high

    def test_independent_skewed_noise_matches_null(self):
        rng = np.random.default_rng(22)
        # Non-zero mean, skewed independent marginals: no cross-feature structure.
        X = rng.exponential(scale=2.0, size=(80, 32)) + 3.0
        res = shesha.feature_permutation_null(X, n_permutations=25, n_splits=12, seed=1)
        assert abs(res.excess) < 0.15
        assert res.p_value > 0.05

    def test_determinism_serialization_dataframe_and_verbose(self, capsys):
        X = _redundant_latent(n_samples=60, n_latent=4, n_features=20, seed=23)
        df = pd.DataFrame(X)
        r1 = shesha.feature_permutation_null(X, n_permutations=8, n_splits=8, seed=5)
        r2 = shesha.feature_permutation_null(df, n_permutations=8, n_splits=8, seed=5, verbose=True)
        out = capsys.readouterr().out
        assert r1 == r2
        assert "[permutation]" in out and "8/8 (100%)" in out
        payload = json.loads(json.dumps(r1.to_dict()))
        assert payload["metadata"]["estimator"] == "feature_permutation_null"
        assert len(payload["null_scores"]) == 8

    def test_small_input_and_validation(self):
        small = shesha.feature_permutation_null(
            np.ones((3, 6)), n_permutations=4, n_splits=4, seed=0
        )
        assert np.isnan(small.observed) and np.isnan(small.p_value)
        assert small.n_valid_permutations == 0 and small.warnings
        assert small == shesha.feature_permutation_null(
            np.ones((3, 6)), n_permutations=4, n_splits=4, seed=0
        )

        X = np.random.default_rng(0).standard_normal((20, 8))
        with pytest.raises(ValueError, match="n_permutations"):
            shesha.feature_permutation_null(X, n_permutations=0)
        with pytest.raises(ValueError, match="Unknown metric"):
            shesha.feature_permutation_null(X, metric="euclidean")
        with pytest.raises(ValueError, match="verbose"):
            shesha.feature_permutation_null(X, verbose=0)

    def test_max_samples_and_nan_propagate(self):
        X = _redundant_latent(n_samples=60, n_latent=4, n_features=16, seed=24)
        sub = shesha.feature_permutation_null(
            X, n_permutations=4, n_splits=6, max_samples=25, seed=0
        )
        assert sub.metadata["n_samples_used"] == 25
        assert sub.n_valid_permutations == 4

        X_zero = X.copy()
        X_zero[0] = 0.0
        prop = shesha.feature_permutation_null(
            X_zero, n_permutations=3, n_splits=5, seed=0, nan_policy="propagate"
        )
        assert np.isnan(prop.observed) and np.isnan(prop.p_value)
        assert prop.warnings
