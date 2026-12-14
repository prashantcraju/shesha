"""
Tests for orthogonal Procrustes disparity (residual Frobenius norm).
"""

import numpy as np
import pandas as pd
import pytest

import shesha
import shesha.core as core
import shesha.sim as sim


def _random_orthogonal(d: int, seed: int, reflection: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    Q = Q * np.sign(np.diag(R))
    if reflection and np.linalg.det(Q) > 0:
        Q[:, 0] *= -1
    elif not reflection and np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


class TestProcrustesDisparityExports:
    def test_exported_from_core_top_level_and_sim(self):
        assert shesha.procrustes_disparity is core.procrustes_disparity
        assert shesha.procrustes_disparity is sim.procrustes_disparity
        assert "procrustes_disparity" in core.__all__
        assert "procrustes_disparity" in shesha.__all__
        assert "procrustes_disparity" in sim.__all__


class TestProcrustesDisparityMath:
    def test_identical_inputs_zero(self):
        X = np.random.default_rng(0).standard_normal((80, 20))
        for center in (True, False):
            for scale in (True, False):
                d = shesha.procrustes_disparity(X, X, center=center, scale=scale)
                assert isinstance(d, float)
                assert d == pytest.approx(0.0, abs=1e-13)

    @pytest.mark.parametrize("reflection", [False, True], ids=["rotation", "reflection"])
    def test_orthogonal_invariance(self, reflection):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((100, 30))
        Q = _random_orthogonal(30, seed=2, reflection=reflection)
        assert shesha.procrustes_disparity(X, X @ Q) == pytest.approx(0.0, abs=1e-12)
        assert shesha.procrustes_disparity(X, X @ Q, scale=False) == pytest.approx(0.0, abs=1e-11)

    def test_translation_invariance_depends_on_center(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((80, 15))
        shift = rng.standard_normal((1, 15)) * 10.0
        assert shesha.procrustes_disparity(X, X + shift, center=True) == pytest.approx(
            0.0, abs=1e-12
        )
        assert shesha.procrustes_disparity(X, X + shift, center=False) > 0.1

    def test_scale_invariance_and_unscaled_exact_norm(self):
        rng = np.random.default_rng(4)
        X = rng.standard_normal((80, 15))
        X_c = X - X.mean(axis=0)
        for alpha in (1e-6, 0.25, 3.5, 1e6):
            assert shesha.procrustes_disparity(X, alpha * X, scale=True) == pytest.approx(
                0.0, abs=1e-11
            )
        # Unscaled residual for Y = alpha * X (or -alpha * X, since -I is orthogonal):
        expected = abs(1.0 - 2.5) * np.linalg.norm(X_c, "fro")
        assert shesha.procrustes_disparity(X, 2.5 * X, scale=False) == pytest.approx(
            expected, rel=1e-12
        )
        assert shesha.procrustes_disparity(X, -2.5 * X, scale=False) == pytest.approx(
            expected, rel=1e-12
        )

    @pytest.mark.parametrize("d_x, d_y", [(20, 20), (10, 25), (30, 12)])
    def test_symmetry(self, d_x, d_y):
        rng = np.random.default_rng(5)
        X = rng.standard_normal((70, d_x))
        Y = rng.standard_normal((70, d_y))
        for center in (True, False):
            for scale in (True, False):
                d_xy = shesha.procrustes_disparity(X, Y, center=center, scale=scale)
                d_yx = shesha.procrustes_disparity(Y, X, center=center, scale=scale)
                assert d_xy == pytest.approx(d_yx, abs=1e-12)

    @pytest.mark.parametrize(
        "dims",
        [(15, 15, 15), (8, 20, 12)],
        ids=["equal_dims", "mixed_dims"],
    )
    def test_triangle_inequality(self, dims):
        rng = np.random.default_rng(6)
        X = rng.standard_normal((60, dims[0]))
        Y = rng.standard_normal((60, dims[1]))
        Z = rng.standard_normal((60, dims[2]))
        d_xy = shesha.procrustes_disparity(X, Y)
        d_yz = shesha.procrustes_disparity(Y, Z)
        d_xz = shesha.procrustes_disparity(X, Z)
        assert d_xz <= d_xy + d_yz + 1e-12
        assert d_xy <= d_xz + d_yz + 1e-12
        assert d_yz <= d_xy + d_xz + 1e-12

    def test_exact_relation_to_procrustes_similarity(self):
        rng = np.random.default_rng(7)
        X = rng.standard_normal((90, 25))
        Y = X @ _random_orthogonal(25, seed=8) + 0.6 * rng.standard_normal((90, 25))

        # scale=True: similarity == 1 - disparity^2 / 2
        d_scaled = shesha.procrustes_disparity(X, Y, center=True, scale=True)
        s_scaled = sim.procrustes_similarity(X, Y, center=True, scale=True)
        assert s_scaled == pytest.approx(1.0 - d_scaled**2 / 2.0, abs=1e-12)
        assert 0.0 <= d_scaled <= np.sqrt(2.0)

        # scale=False: similarity == 1 - disparity^2 / (||X_c||_F^2 + ||Y_c||_F^2)
        d_raw = shesha.procrustes_disparity(X, Y, center=True, scale=False)
        s_raw = sim.procrustes_similarity(X, Y, center=True, scale=False)
        X_c = X - X.mean(axis=0)
        Y_c = Y - Y.mean(axis=0)
        total_energy = float(np.sum(X_c**2) + np.sum(Y_c**2))
        assert s_raw == pytest.approx(1.0 - d_raw**2 / total_energy, abs=1e-12)

    def test_orthogonal_subspaces_attain_sqrt_two(self):
        rng = np.random.default_rng(9)
        A = rng.standard_normal((20, 6))
        A -= A.mean(axis=0)
        B = rng.standard_normal((20, 8))
        B -= B.mean(axis=0)
        X = np.vstack([A, np.zeros((20, 6))])
        Y = np.vstack([np.zeros((20, 8)), B])
        assert shesha.procrustes_disparity(X, Y) == pytest.approx(np.sqrt(2.0), abs=1e-12)

    def test_monotonic_with_noise(self):
        rng = np.random.default_rng(10)
        X = rng.standard_normal((100, 20))
        Q = _random_orthogonal(20, seed=11)
        E = rng.standard_normal((100, 20))
        sigmas = [0.0, 0.05, 0.2, 0.5, 1.5, 5.0]
        scores = [shesha.procrustes_disparity(X, X @ Q + s * E) for s in sigmas]
        assert scores[0] < 1e-12
        assert all(a < b for a, b in zip(scores, scores[1:]))


class TestProcrustesDisparityDifferentDims:
    def test_zero_padded_rotation_is_zero(self):
        rng = np.random.default_rng(12)
        X = rng.standard_normal((80, 10))
        X_padded = np.hstack([X, np.zeros((80, 15))])
        Q = _random_orthogonal(25, seed=13)
        Y = X_padded @ Q
        assert shesha.procrustes_disparity(X, Y) == pytest.approx(0.0, abs=1e-12)
        assert shesha.procrustes_disparity(Y, X) == pytest.approx(0.0, abs=1e-12)

    def test_matches_explicit_zero_padding(self):
        rng = np.random.default_rng(14)
        X = rng.standard_normal((60, 7))
        Y = rng.standard_normal((60, 19))
        X_pad = np.hstack([X, np.zeros((60, 12))])
        assert shesha.procrustes_disparity(X, Y) == pytest.approx(
            shesha.procrustes_disparity(X_pad, Y), abs=1e-14
        )
        assert shesha.procrustes_disparity(Y, X) == pytest.approx(
            shesha.procrustes_disparity(Y, X_pad), abs=1e-14
        )

    def test_single_feature_supported(self):
        rng = np.random.default_rng(15)
        X = rng.standard_normal((50, 1))
        Y = rng.standard_normal((50, 5))
        d = shesha.procrustes_disparity(X, Y)
        assert np.isfinite(d)
        assert 0.0 <= d <= np.sqrt(2.0)
        assert shesha.procrustes_disparity(X, -X) == pytest.approx(0.0, abs=1e-13)


class TestProcrustesDisparityEdgeCases:
    def test_constant_individual_columns_are_valid(self):
        rng = np.random.default_rng(16)
        X = rng.standard_normal((60, 10))
        X[:, 0] = 0.0
        X[:, 3] = 5.0
        Q = _random_orthogonal(10, seed=17)
        Y = (X - X.mean(axis=0)) @ Q
        assert shesha.procrustes_disparity(X, Y) == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize(
        "X, Y, center",
        [
            (np.zeros((10, 4)), np.ones((10, 4)), True),
            (np.full((10, 4), 1e8), np.random.default_rng(0).standard_normal((10, 4)), True),
            (np.zeros((10, 4)), np.random.default_rng(0).standard_normal((10, 4)), False),
            (np.ones((1, 4)), np.ones((1, 4)), True),
            (np.empty((0, 4)), np.empty((0, 4)), True),
            (np.empty((10, 0)), np.empty((10, 0)), True),
        ],
        ids=["zeros", "huge_const", "zero_uncentered", "one_row", "zero_rows", "zero_cols"],
    )
    def test_unscalable_returns_nan_when_scale_true(self, X, Y, center):
        assert np.isnan(shesha.procrustes_disparity(X, Y, center=center, scale=True))

    def test_zero_or_constant_with_scale_false(self):
        rng = np.random.default_rng(18)
        Y = rng.standard_normal((20, 5))
        Y_c = Y - Y.mean(axis=0)
        assert shesha.procrustes_disparity(
            np.full((20, 5), 1e8), Y, center=True, scale=False
        ) == pytest.approx(np.linalg.norm(Y_c, "fro"), rel=1e-12)
        assert shesha.procrustes_disparity(
            np.ones((20, 5)), np.full((20, 5), 7.0), center=True, scale=False
        ) == pytest.approx(0.0, abs=1e-12)

    def test_invalid_inputs_raise_value_error(self):
        rng = np.random.default_rng(19)
        X = rng.standard_normal((20, 5))
        Y = rng.standard_normal((20, 5))

        with pytest.raises(ValueError, match="2-dimensional"):
            shesha.procrustes_disparity(np.ones(20), Y)
        with pytest.raises(ValueError, match="2-dimensional"):
            shesha.procrustes_disparity(X, np.ones((2, 10, 5)))
        with pytest.raises(ValueError, match="same number of samples"):
            shesha.procrustes_disparity(X, Y[:15])
        with pytest.raises(ValueError, match="same number of samples"):
            shesha.procrustes_disparity(X, Y[:15], n_bootstrap_ci=5, seed=0)
        with pytest.raises(ValueError, match="same number of samples"):
            shesha.procrustes_disparity(X, Y[:15], return_type="result")

        X_nan = X.copy()
        X_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            shesha.procrustes_disparity(X_nan, Y)

        Y_inf = Y.copy()
        Y_inf[1, 1] = np.inf
        with pytest.raises(ValueError, match="finite"):
            shesha.procrustes_disparity(X, Y_inf)

        with pytest.raises(ValueError, match="center must be a boolean"):
            shesha.procrustes_disparity(X, Y, center=1)
        with pytest.raises(ValueError, match="scale must be a boolean"):
            shesha.procrustes_disparity(X, Y, scale="yes")
        with pytest.raises(ValueError, match="verbose must be a boolean"):
            shesha.procrustes_disparity(X, Y, verbose=1)
        with pytest.raises(ValueError, match="return_type"):
            shesha.procrustes_disparity(X, Y, return_type="dict")
        with pytest.raises(ValueError, match="ci must be"):
            shesha.procrustes_disparity(X, Y, ci=1.5)
        with pytest.raises(ValueError, match="n_bootstrap_ci"):
            shesha.procrustes_disparity(X, Y, n_bootstrap_ci=0)

        df_bad = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]})
        with pytest.raises(ValueError, match="non-numeric column"):
            shesha.procrustes_disparity(df_bad, rng.standard_normal((3, 2)))


class TestProcrustesDisparityBootstrapAndResult:
    def test_result_bounds_and_scale_false_interval(self):
        rng = np.random.default_rng(20)
        X = rng.standard_normal((120, 8))
        Y = X + 0.5 * rng.standard_normal((120, 8))

        res_scaled = shesha.procrustes_disparity(
            X, Y, scale=True, n_bootstrap_ci=60, seed=0, return_type="result"
        )
        assert 0.0 <= res_scaled.data_ci_low <= res_scaled.data_ci_high <= np.sqrt(2.0)
        assert res_scaled.monte_carlo_se == 0.0
        assert res_scaled.metadata["estimator"] == "procrustes_disparity"
        assert res_scaled.metadata["center"] is True
        assert res_scaled.metadata["scale"] is True

        # With scale=False, half-sample RMS rescaling keeps the interval around estimate.
        res_raw = shesha.procrustes_disparity(
            X, Y, scale=False, n_bootstrap_ci=80, seed=0, return_type="result"
        )
        assert res_raw.estimate == pytest.approx(
            shesha.procrustes_disparity(X, Y, scale=False), abs=1e-12
        )
        assert res_raw.data_ci_low <= res_raw.estimate <= res_raw.data_ci_high

    def test_unestimable_result_reports_skipped_resamples(self):
        res = shesha.procrustes_disparity(
            np.ones((10, 3)), np.ones((10, 3)), n_bootstrap_ci=5, seed=0, return_type="result"
        )
        assert np.isnan(res.estimate)
        assert res.n_bootstraps == 0
        assert "5 of 5 half-sample resamples" in res.warnings[0]

    def test_verbose_preserves_results(self, capsys):
        rng = np.random.default_rng(21)
        X = rng.standard_normal((60, 8))
        Y = rng.standard_normal((60, 12))

        quiet_dict = shesha.procrustes_disparity(X, Y, n_bootstrap_ci=10, seed=2)
        noisy_dict = shesha.procrustes_disparity(X, Y, n_bootstrap_ci=10, seed=2, verbose=True)
        out_dict = capsys.readouterr().out
        assert quiet_dict == noisy_dict
        assert "[bootstrap]" in out_dict and "10/10 (100%)" in out_dict

        quiet_res = shesha.procrustes_disparity(
            X, Y, n_bootstrap_ci=10, seed=2, return_type="result"
        )
        noisy_res = shesha.procrustes_disparity(
            X, Y, n_bootstrap_ci=10, seed=2, return_type="result", verbose=True
        )
        out_res = capsys.readouterr().out
        assert quiet_res == noisy_res
        assert "[bootstrap]" in out_res and "10/10 (100%)" in out_res

    def test_subsample_convergence_integration(self):
        rng = np.random.default_rng(22)
        X = rng.standard_normal((80, 6))
        Y = X + 0.4 * rng.standard_normal((80, 6))
        diag = shesha.subsample_convergence(
            shesha.procrustes_disparity, X, Y, n_resamples=20, resample_seed=0
        )
        assert diag.metadata["metric"] == "procrustes_disparity"
        assert np.isfinite(diag.estimate)
        assert np.isfinite(diag.standard_error)
