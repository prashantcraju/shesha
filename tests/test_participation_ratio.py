"""
Participation ratio (Gao et al., 2017).
"""

import numpy as np
import pytest

import shesha


def _reference(X):
    eigvals = np.linalg.eigvalsh(np.cov(X, rowvar=False))
    return eigvals.sum() ** 2 / np.sum(eigvals**2)


class TestParticipationRatio:
    def test_matches_covariance_eigenvalues(self):
        X = np.random.default_rng(0).standard_normal((200, 15)) * np.linspace(0.2, 3.0, 15)
        assert shesha.participation_ratio(X) == pytest.approx(_reference(X), rel=1e-10)

    def test_known_spectrum(self):
        rng = np.random.default_rng(1)
        Q = np.linalg.qr(rng.standard_normal((20, 20)))[0]
        # Exactly k equal-variance orthogonal directions give PR = k.
        Z = rng.standard_normal((400, 5))
        Z -= Z.mean(axis=0)
        Z = np.linalg.qr(Z)[0]
        X = Z @ Q[:5]
        assert shesha.participation_ratio(X) == pytest.approx(5.0, rel=1e-8)

    def test_rank_one_is_one(self):
        rng = np.random.default_rng(2)
        X = np.outer(rng.standard_normal(100), rng.standard_normal(30))
        assert shesha.participation_ratio(X) == pytest.approx(1.0)

    def test_rotation_and_scale_invariant(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((150, 10)) * np.arange(1, 11)
        Q = np.linalg.qr(rng.standard_normal((10, 10)))[0]
        pr = shesha.participation_ratio(X)
        assert shesha.participation_ratio(X @ Q) == pytest.approx(pr, rel=1e-10)
        assert shesha.participation_ratio(1e-6 * X + 5.0) == pytest.approx(pr, rel=1e-8)

    def test_bounded_by_rank(self):
        X = np.random.default_rng(4).standard_normal((8, 50))
        pr = shesha.participation_ratio(X)
        assert 1.0 <= pr <= 7.0

    def test_center_false_uses_second_moment(self):
        X = np.random.default_rng(5).standard_normal((100, 6)) + 10.0
        assert shesha.participation_ratio(X, center=False) < shesha.participation_ratio(X)
        eigvals = np.linalg.eigvalsh(X.T @ X)
        expected = eigvals.sum() ** 2 / np.sum(eigvals**2)
        assert shesha.participation_ratio(X, center=False) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "X",
        [np.zeros((10, 4)), np.full((10, 4), 3.0), np.ones((1, 4))],
        ids=["zeros", "const", "one_row"],
    )
    def test_undefined_is_nan(self, X):
        assert np.isnan(shesha.participation_ratio(X))

    def test_invalid_input(self):
        with pytest.raises(ValueError, match="2-dimensional"):
            shesha.participation_ratio(np.ones(5))
        with pytest.raises(ValueError, match="finite"):
            shesha.participation_ratio(np.array([[1.0, np.nan], [0.0, 1.0]]))

    def test_legacy_bootstrap_dict(self):
        X = np.random.default_rng(6).standard_normal((60, 8))
        out = shesha.participation_ratio(X, n_bootstrap_ci=30, seed=0)
        assert out["n_bootstraps"] == 30
        assert out["ci_low"] <= out["ci_high"]

    def test_result_interval_within_bounds(self):
        X = np.random.default_rng(7).standard_normal((40, 30))
        result = shesha.participation_ratio(X, n_bootstrap_ci=50, seed=0, return_type="result")
        assert 1.0 <= result.data_ci_low <= result.data_ci_high <= 30.0
        assert result.metadata["center"] is True
