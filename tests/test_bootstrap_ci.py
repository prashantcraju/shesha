"""Tests for bootstrap confidence interval functionality."""

import numpy as np
import pytest

import shesha
from shesha.bio import perturbation_coherence, perturbation_effect_size
from shesha.sim import cka, cka_debiased, cka_linear, procrustes_similarity
from shesha.sim import rdm_similarity as sim_rdm_similarity

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def X():
    rng = np.random.default_rng(320)
    return rng.standard_normal((100, 50))


@pytest.fixture
def X_structured():
    """Data with strong internal structure (high stability)."""
    rng = np.random.default_rng(320)
    latent = rng.standard_normal((100, 5))
    projection = rng.standard_normal((5, 50))
    return latent @ projection


@pytest.fixture
def y():
    rng = np.random.default_rng(320)
    return rng.integers(0, 3, size=100)


@pytest.fixture
def y_binary():
    return np.array([0] * 50 + [1] * 50)


@pytest.fixture
def X2():
    rng = np.random.default_rng(99)
    return rng.standard_normal((100, 50))


@pytest.fixture
def bio_data():
    rng = np.random.default_rng(320)
    X_ctrl = rng.standard_normal((200, 30))
    shift = rng.standard_normal(30) * 2
    X_pert = X_ctrl[:100] + shift + rng.standard_normal((100, 30)) * 0.3
    return X_ctrl, X_pert


# ============================================================================
# Helper to validate CI dict structure
# ============================================================================


def assert_valid_ci_dict(result, ci_level=0.95):
    """Check that the result is a well-formed CI dictionary."""
    assert isinstance(result, dict)
    required_keys = {"mean", "ci_low", "ci_high", "std", "n_bootstraps", "ci_level"}
    assert set(result.keys()) == required_keys

    assert isinstance(result["mean"], float)
    assert isinstance(result["ci_low"], float)
    assert isinstance(result["ci_high"], float)
    assert isinstance(result["std"], float)
    assert isinstance(result["n_bootstraps"], int)
    assert result["ci_level"] == ci_level

    assert result["ci_low"] <= result["mean"] <= result["ci_high"]
    assert result["std"] >= 0
    assert result["n_bootstraps"] > 0


# ============================================================================
# Core module tests
# ============================================================================


class TestFeatureSplitCI:
    def test_returns_dict(self, X):
        result = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=20)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X):
        result = shesha.feature_split(X, n_splits=5, seed=320)
        assert isinstance(result, float)

    def test_deterministic(self, X):
        r1 = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=20)
        r2 = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=20)
        assert r1 == r2

    def test_custom_ci_level(self, X):
        result = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=50, ci=0.99)
        assert_valid_ci_dict(result, ci_level=0.99)

    def test_wider_ci_at_higher_level(self, X):
        r95 = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=200)
        r99 = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=200, ci=0.99)
        width_95 = r95["ci_high"] - r95["ci_low"]
        width_99 = r99["ci_high"] - r99["ci_low"]
        assert width_99 >= width_95

    def test_structured_data_tight_ci(self, X_structured):
        result = shesha.feature_split(X_structured, n_splits=10, seed=320, n_bootstrap_ci=100)
        assert_valid_ci_dict(result)
        assert result["std"] < 0.1


@pytest.mark.filterwarnings("ignore:sample_split correlates unmatched:FutureWarning")
class TestSampleSplitCI:
    def test_returns_dict(self, X):
        result = shesha.sample_split(X, n_splits=5, seed=320, n_bootstrap_ci=20)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X):
        result = shesha.sample_split(X, n_splits=5, seed=320)
        assert isinstance(result, float)


@pytest.mark.filterwarnings("ignore:anchor_stability correlates flattened:FutureWarning")
class TestAnchorStabilityCI:
    def test_returns_dict(self, X):
        result = shesha.anchor_stability(X, n_splits=5, seed=320, n_bootstrap_ci=20)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X):
        result = shesha.anchor_stability(X, n_splits=5, seed=320)
        assert isinstance(result, float)


class TestVarianceRatioCI:
    def test_returns_dict(self, X, y):
        result = shesha.variance_ratio(X, y, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, y):
        result = shesha.variance_ratio(X, y)
        assert isinstance(result, float)

    def test_deterministic(self, X, y):
        r1 = shesha.variance_ratio(X, y, n_bootstrap_ci=20, seed=320)
        r2 = shesha.variance_ratio(X, y, n_bootstrap_ci=20, seed=320)
        assert r1 == r2


class TestSupervisedAlignmentCI:
    def test_returns_dict(self, X, y):
        result = shesha.supervised_alignment(X, y, seed=320, n_bootstrap_ci=20)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, y):
        result = shesha.supervised_alignment(X, y, seed=320)
        assert isinstance(result, float)


class TestClassSeparationRatioCI:
    def test_returns_dict(self, X, y):
        result = shesha.class_separation_ratio(X, y, n_bootstrap=5, seed=320, n_bootstrap_ci=20)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, y):
        result = shesha.class_separation_ratio(X, y, n_bootstrap=5, seed=320)
        assert isinstance(result, float)


class TestLdaStabilityCI:
    def test_returns_dict(self, X, y_binary):
        result = shesha.lda_stability(X, y_binary, n_bootstrap=5, seed=320, n_bootstrap_ci=20)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, y_binary):
        result = shesha.lda_stability(X, y_binary, n_bootstrap=5, seed=320)
        assert isinstance(result, float)


class TestRdmSimilarityCI:
    def test_returns_dict(self, X, X2):
        result = shesha.rdm_similarity(X, X2, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, X2):
        result = shesha.rdm_similarity(X, X2)
        assert isinstance(result, float)

    def test_self_similarity_high(self, X):
        result = shesha.rdm_similarity(X, X, n_bootstrap_ci=50, seed=320)
        assert result["mean"] > 0.95


class TestRdmDriftCI:
    def test_returns_dict(self, X, X2):
        result = shesha.rdm_drift(X, X2, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, X2):
        result = shesha.rdm_drift(X, X2)
        assert isinstance(result, float)


class TestProcrustesDisparityCI:
    def test_returns_dict(self, X, X2):
        result = shesha.procrustes_disparity(X, X2, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, X2):
        result = shesha.procrustes_disparity(X, X2)
        assert isinstance(result, float)

    def test_deterministic(self, X, X2):
        r1 = shesha.procrustes_disparity(X, X2, n_bootstrap_ci=20, seed=320)
        r2 = shesha.procrustes_disparity(X, X2, n_bootstrap_ci=20, seed=320)
        assert r1 == r2

    def test_rotated_copy_near_zero_disparity(self, X):
        rng = np.random.default_rng(7)
        Q = np.linalg.qr(rng.standard_normal((50, 50)))[0]
        Y = X @ Q
        result = shesha.procrustes_disparity(X, Y, n_bootstrap_ci=30, seed=320)
        assert result["mean"] < 1e-10


# ============================================================================
# Bio module tests
# ============================================================================


class TestPerturbationCoherenceCI:
    def test_returns_dict(self, bio_data):
        X_ctrl, X_pert = bio_data
        result = perturbation_coherence(X_ctrl, X_pert, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, bio_data):
        X_ctrl, X_pert = bio_data
        result = perturbation_coherence(X_ctrl, X_pert)
        assert isinstance(result, float)

    def test_strong_perturbation_high_coherence(self, bio_data):
        X_ctrl, X_pert = bio_data
        result = perturbation_coherence(X_ctrl, X_pert, n_bootstrap_ci=50, seed=320)
        assert result["mean"] > 0.7
        assert result["ci_low"] > 0.5

    def test_methods(self, bio_data):
        X_ctrl, X_pert = bio_data
        for method in ["standard", "whitened"]:
            result = perturbation_coherence(
                X_ctrl, X_pert, method=method, n_bootstrap_ci=20, seed=320
            )
            assert_valid_ci_dict(result)

    def test_seeded_subsampled_bootstrap_is_deterministic(self):
        rng = np.random.default_rng(7)
        X_ctrl = rng.standard_normal((100, 12))
        X_pert = rng.standard_normal((100, 12)) + 0.2
        kwargs = dict(seed=320, max_samples=25, n_bootstrap_ci=20)
        first = perturbation_coherence(X_ctrl, X_pert, **kwargs)
        second = perturbation_coherence(X_ctrl, X_pert, **kwargs)
        assert first == second


class TestPerturbationEffectSizeCI:
    def test_returns_dict(self, bio_data):
        X_ctrl, X_pert = bio_data
        result = perturbation_effect_size(X_ctrl, X_pert, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, bio_data):
        X_ctrl, X_pert = bio_data
        result = perturbation_effect_size(X_ctrl, X_pert)
        assert isinstance(result, float)

    def test_positive_effect_size(self, bio_data):
        X_ctrl, X_pert = bio_data
        result = perturbation_effect_size(X_ctrl, X_pert, n_bootstrap_ci=50, seed=320)
        assert result["mean"] > 0
        assert result["ci_low"] > 0


# ============================================================================
# Sim module tests
# ============================================================================


class TestCkaLinearCI:
    def test_returns_dict(self, X, X2):
        result = cka_linear(X, X2, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, X2):
        result = cka_linear(X, X2)
        assert isinstance(result, float)

    def test_self_similarity(self, X):
        result = cka_linear(X, X, n_bootstrap_ci=50, seed=320)
        assert result["mean"] > 0.95


class TestCkaDebiasedCI:
    def test_returns_dict(self, X, X2):
        result = cka_debiased(X, X2, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, X2):
        result = cka_debiased(X, X2)
        assert isinstance(result, float)


class TestCkaUnifiedCI:
    def test_standard(self, X, X2):
        result = cka(X, X2, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_debiased(self, X, X2):
        result = cka(X, X2, debiased=True, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, X2):
        result = cka(X, X2)
        assert isinstance(result, float)


class TestProcrustesCI:
    def test_returns_dict(self, X, X2):
        result = procrustes_similarity(X, X2, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, X2):
        result = procrustes_similarity(X, X2)
        assert isinstance(result, float)

    def test_rotated_copy_high_similarity(self, X):
        rng = np.random.default_rng(7)
        Q = np.linalg.qr(rng.standard_normal((50, 50)))[0]
        Y = X @ Q
        result = procrustes_similarity(X, Y, n_bootstrap_ci=50, seed=320)
        assert result["mean"] > 0.95


class TestSimRdmSimilarityCI:
    def test_returns_dict(self, X, X2):
        result = sim_rdm_similarity(X, X2, n_bootstrap_ci=20, seed=320)
        assert_valid_ci_dict(result)

    def test_backward_compat(self, X, X2):
        result = sim_rdm_similarity(X, X2)
        assert isinstance(result, float)


# ============================================================================
# Edge cases
# ============================================================================


class TestEdgeCases:
    def test_n_bootstrap_ci_zero_returns_float(self, X):
        """n_bootstrap_ci=None should return float (not triggered)."""
        result = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=None)
        assert isinstance(result, float)

    def test_small_n_bootstrap(self, X):
        """Even very small n_bootstrap_ci should work."""
        result = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=3)
        assert_valid_ci_dict(result)

    def test_ci_bounds(self, X):
        """CI level 0.5 should give narrower interval than 0.99."""
        r50 = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=100, ci=0.50)
        r99 = shesha.feature_split(X, n_splits=5, seed=320, n_bootstrap_ci=100, ci=0.99)
        assert (r99["ci_high"] - r99["ci_low"]) >= (r50["ci_high"] - r50["ci_low"])


class TestVerboseProgress:
    def test_silent_by_default(self, X, capsys):
        shesha.feature_split(X, n_splits=3, seed=320, n_bootstrap_ci=10)
        assert capsys.readouterr().out == ""

    def test_noop_without_bootstrap(self, X, capsys):
        shesha.feature_split(X, n_splits=3, seed=320, verbose=True)
        assert capsys.readouterr().out == ""

    def test_legacy_dict_verbose_prints_and_preserves_result(self, X, X2, y, bio_data, capsys):
        quiet = shesha.feature_split(X, n_splits=3, seed=320, n_bootstrap_ci=10)
        noisy = shesha.feature_split(X, n_splits=3, seed=320, n_bootstrap_ci=10, verbose=True)
        out = capsys.readouterr().out
        assert quiet == noisy
        assert "[bootstrap]" in out and "10/10 (100%)" in out

        q_cka = cka_linear(X, X2, n_bootstrap_ci=12, seed=1)
        n_cka = cka_linear(X, X2, n_bootstrap_ci=12, seed=1, verbose=True)
        out_cka = capsys.readouterr().out
        assert q_cka == n_cka and "12/12 (100%)" in out_cka

        q_vr = shesha.variance_ratio(X, y, n_bootstrap_ci=8, seed=1)
        n_vr = shesha.variance_ratio(X, y, n_bootstrap_ci=8, seed=1, verbose=True)
        out_vr = capsys.readouterr().out
        assert q_vr == n_vr and "8/8 (100%)" in out_vr

        X_ctrl, X_pert = bio_data
        q_bio = perturbation_coherence(X_ctrl, X_pert, n_bootstrap_ci=8, seed=1)
        n_bio = perturbation_coherence(X_ctrl, X_pert, n_bootstrap_ci=8, seed=1, verbose=True)
        out_bio = capsys.readouterr().out
        assert q_bio == n_bio and "8/8 (100%)" in out_bio

    def test_result_mode_verbose_prints_and_preserves_equality(self, X, X2, y, bio_data, capsys):
        q_fs = shesha.feature_split(
            X, n_splits=3, seed=320, n_bootstrap_ci=10, return_type="result"
        )
        n_fs = shesha.feature_split(
            X, n_splits=3, seed=320, n_bootstrap_ci=10, return_type="result", verbose=True
        )
        out_fs = capsys.readouterr().out
        assert q_fs == n_fs and "10/10 (100%)" in out_fs

        q_rep = shesha.replicate_stability(X, X2, n_bootstrap_ci=10, seed=1, return_type="result")
        n_rep = shesha.replicate_stability(
            X, X2, n_bootstrap_ci=10, seed=1, return_type="result", verbose=True
        )
        out_rep = capsys.readouterr().out
        assert q_rep == n_rep and "10/10 (100%)" in out_rep

        q_anc = shesha.anchor_profile_stability(
            X, X2, anchor_ids=np.arange(10), n_bootstrap_ci=10, seed=1, return_type="result"
        )
        n_anc = shesha.anchor_profile_stability(
            X,
            X2,
            anchor_ids=np.arange(10),
            n_bootstrap_ci=10,
            seed=1,
            return_type="result",
            verbose=True,
        )
        out_anc = capsys.readouterr().out
        assert q_anc == n_anc and "10/10 (100%)" in out_anc

        q_pr = shesha.participation_ratio(X, n_bootstrap_ci=10, seed=1, return_type="result")
        n_pr = shesha.participation_ratio(
            X, n_bootstrap_ci=10, seed=1, return_type="result", verbose=True
        )
        out_pr = capsys.readouterr().out
        assert q_pr == n_pr and "10/10 (100%)" in out_pr

        X_ctrl, X_pert = bio_data
        q_es = perturbation_effect_size(
            X_ctrl, X_pert, n_bootstrap_ci=10, seed=1, return_type="result"
        )
        n_es = perturbation_effect_size(
            X_ctrl, X_pert, n_bootstrap_ci=10, seed=1, return_type="result", verbose=True
        )
        out_es = capsys.readouterr().out
        assert q_es == n_es and "10/10 (100%)" in out_es

    def test_subsample_convergence_verbose(self, X, X2, capsys):
        q = shesha.subsample_convergence(cka_linear, X, X2, n_resamples=6, resample_seed=0)
        n = shesha.subsample_convergence(
            cka_linear, X, X2, n_resamples=6, resample_seed=0, verbose=True
        )
        out = capsys.readouterr().out
        assert q == n
        assert "[subsample f=0.25]" in out and "6/6 (100%)" in out

    def test_non_bool_verbose_raises(self, X):
        with pytest.raises(ValueError, match="verbose must be a boolean"):
            shesha.feature_split(X, n_splits=3, verbose=1)
