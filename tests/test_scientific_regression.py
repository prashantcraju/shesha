"""
Scientific regression tests for matched-replicate, RDM, and similarity metrics.

Covers the core scientific invariants tracked in issue #31:

1. Observation IDs faithfully restore alignment under arbitrary permutations.
2. Misordered samples without IDs lose correspondence, and partial/ambiguous
   ID specifications are explicitly rejected.
3. Identical replicates (and exact metric invariances) score 1.0 (0.0 for drift).
4. Increasing additive noise degrades stability and similarity monotonically.
5. Duplicate observations, distance ties (partial and complete), and missing
   IDs behave explicitly and deterministically.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist, pdist
from scipy.stats import pearsonr, spearmanr

import shesha
from shesha import sim
from shesha.replicate import PROPAGATED_WARNING

METRICS = ("cosine", "correlation", "euclidean")
CORR_METHODS = ("spearman", "pearson")


def _coupled_replicates(n_samples=120, n_latent=6, n_features_a=32, n_features_b=24, seed=0):
    """Build matched replicates plus fixed unit-scale noise arrays for coupled sweeps."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n_samples, n_latent))
    W_a = rng.standard_normal((n_latent, n_features_a))
    W_b = rng.standard_normal((n_latent, n_features_b))
    signal_a = latent @ W_a
    signal_b = latent @ W_b
    eps_a = rng.standard_normal((n_samples, n_features_a))
    eps_b = rng.standard_normal((n_samples, n_features_b))
    return signal_a, signal_b, eps_a, eps_b


def _random_orthogonal(dim, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return Q


# =============================================================================
# 1. IDs correctly restore alignment
# =============================================================================


class TestIdAlignmentRestoration:
    @pytest.mark.parametrize("metric", METRICS)
    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_replicate_stability_restores_alignment_all_metrics_methods(self, metric, method):
        sig_a, sig_b, eps_a, eps_b = _coupled_replicates(n_samples=80, seed=10)
        X_a = sig_a + 0.3 * eps_a
        X_b = sig_b + 0.3 * eps_b
        ids = np.array([f"obs_{i:03d}" for i in range(X_a.shape[0])])
        perm_b = np.random.default_rng(11).permutation(X_a.shape[0])

        baseline = shesha.replicate_stability(X_a, X_b, metric=metric, method=method)
        restored = shesha.replicate_stability(
            X_a,
            X_b[perm_b],
            ids_a=ids,
            ids_b=ids[perm_b],
            metric=metric,
            method=method,
        )
        assert restored == pytest.approx(baseline, abs=1e-12)

    def test_replicate_stability_invariant_to_independent_permutations_of_both(self):
        sig_a, sig_b, eps_a, eps_b = _coupled_replicates(n_samples=90, seed=12)
        X_a = sig_a + 0.25 * eps_a
        X_b = sig_b + 0.25 * eps_b
        ids = np.array([f"stim_{i}" for i in range(X_a.shape[0])])
        rng = np.random.default_rng(13)
        perm_a = rng.permutation(X_a.shape[0])
        perm_b = rng.permutation(X_a.shape[0])

        baseline = shesha.replicate_stability(X_a, X_b, return_type="result")
        restored = shesha.replicate_stability(
            X_a[perm_a],
            X_b[perm_b],
            ids_a=ids[perm_a],
            ids_b=ids[perm_b],
            return_type="result",
        )
        assert restored.estimate == pytest.approx(baseline.estimate, abs=1e-12)
        assert baseline.metadata["aligned_by_ids"] is False
        assert restored.metadata["aligned_by_ids"] is True

    def test_replicate_stability_result_and_ci_match_after_reordering_b(self):
        sig_a, sig_b, eps_a, eps_b = _coupled_replicates(n_samples=70, seed=14)
        X_a = sig_a + 0.3 * eps_a
        X_b = sig_b + 0.3 * eps_b
        ids = np.arange(100, 100 + X_a.shape[0])
        perm_b = np.random.default_rng(15).permutation(X_a.shape[0])

        base = shesha.replicate_stability(
            X_a, X_b, ids_a=ids, ids_b=ids, n_bootstrap_ci=40, seed=7, return_type="result"
        )
        aligned = shesha.replicate_stability(
            X_a,
            X_b[perm_b],
            ids_a=ids,
            ids_b=ids[perm_b],
            n_bootstrap_ci=40,
            seed=7,
            return_type="result",
        )
        assert aligned == base

    @pytest.mark.parametrize("metric", METRICS)
    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_anchor_profile_restores_alignment_and_component_scores(self, metric, method):
        sig_a, sig_b, eps_a, eps_b = _coupled_replicates(n_samples=60, seed=16)
        X_a = sig_a + 0.3 * eps_a
        X_b = sig_b + 0.3 * eps_b
        ids = np.array([f"item_{i}" for i in range(60)])
        rng = np.random.default_rng(17)
        perm_a = rng.permutation(60)
        perm_b = rng.permutation(60)

        anchor_idx = np.arange(8)
        probe_idx = np.arange(8, 45)
        baseline = shesha.anchor_profile_stability(
            X_a,
            X_b,
            anchor_ids=anchor_idx,
            probe_ids=probe_idx,
            metric=metric,
            method=method,
            return_type="result",
        )
        restored = shesha.anchor_profile_stability(
            X_a[perm_a],
            X_b[perm_b],
            anchor_ids=ids[anchor_idx],
            probe_ids=ids[probe_idx],
            ids_a=ids[perm_a],
            ids_b=ids[perm_b],
            metric=metric,
            method=method,
            return_type="result",
        )
        assert restored.estimate == pytest.approx(baseline.estimate, abs=1e-12)
        np.testing.assert_allclose(restored.component_scores, baseline.component_scores, atol=1e-12)

    def test_id_types_series_index_multiindex_and_negative_ints(self):
        sig_a, sig_b, eps_a, eps_b = _coupled_replicates(n_samples=40, seed=18)
        X_a = sig_a + 0.2 * eps_a
        X_b = sig_b + 0.2 * eps_b
        perm = np.random.default_rng(19).permutation(40)
        expected = shesha.replicate_stability(X_a, X_b)

        id_variants = [
            np.arange(-20, 20),
            pd.Series([f"s_{i}" for i in range(40)]),
            pd.Index([f"idx_{i}" for i in range(40)]),
            pd.MultiIndex.from_tuples([(f"batch_{i // 10}", i % 10) for i in range(40)]),
        ]
        for ids in id_variants:
            ids_b = ids[perm]
            score = shesha.replicate_stability(X_a, X_b[perm], ids_a=ids, ids_b=ids_b)
            assert score == pytest.approx(expected, abs=1e-12)

    def test_id_alignment_matches_nan_policy_omit_when_zero_row_moves(self):
        sig_a, sig_b, eps_a, eps_b = _coupled_replicates(n_samples=35, seed=20)
        X_a = sig_a + 0.2 * eps_a
        X_b = sig_b + 0.2 * eps_b
        X_a[4] = 0.0  # undefined cosine distance for observation 4
        ids = np.array([f"cell_{i}" for i in range(35)])
        perm = np.random.default_rng(21).permutation(35)

        with pytest.warns(UserWarning, match="Omitted 34"):
            expected = shesha.replicate_stability(X_a, X_b, nan_policy="omit")
        with pytest.warns(UserWarning, match="Omitted 34"):
            restored = shesha.replicate_stability(
                X_a, X_b[perm], ids_a=ids, ids_b=ids[perm], nan_policy="omit"
            )
        assert restored == pytest.approx(expected, abs=1e-12)


# =============================================================================
# 2. Misordered samples without IDs & explicit rejection of incomplete IDs
# =============================================================================


class TestMisorderedAndIncompleteIds:
    @pytest.mark.parametrize("metric", METRICS)
    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_misordered_unlabeled_replicates_collapse_correspondence(self, metric, method):
        sig_a, sig_b, eps_a, eps_b = _coupled_replicates(n_samples=140, seed=30)
        X_a = sig_a + 0.2 * eps_a
        X_b = sig_b + 0.2 * eps_b
        order = np.random.default_rng(31).permutation(140)

        aligned_rep = shesha.replicate_stability(X_a, X_b, metric=metric, method=method)
        shuffled_rep = shesha.replicate_stability(X_a, X_b[order], metric=metric, method=method)
        assert aligned_rep > 0.7
        assert abs(shuffled_rep) < 0.12

        aligned_anc = shesha.anchor_profile_stability(
            X_a, X_b, anchor_ids=np.arange(15), metric=metric, method=method
        )
        shuffled_anc = shesha.anchor_profile_stability(
            X_a, X_b[order], anchor_ids=np.arange(15), metric=metric, method=method
        )
        assert aligned_anc > 0.7
        assert abs(shuffled_anc) < 0.15

    def test_misordered_unlabeled_paired_similarity_and_drift_collapse(self):
        rng = np.random.default_rng(32)
        X = rng.standard_normal((120, 6)) @ rng.standard_normal((6, 20))
        Y = X @ _random_orthogonal(20, seed=33) + 0.15 * rng.standard_normal((120, 20))
        order = rng.permutation(120)

        assert shesha.rdm_similarity(X, Y) > 0.9
        assert abs(shesha.rdm_similarity(X, Y[order])) < 0.12
        assert shesha.rdm_drift(X, Y) < 0.1
        assert shesha.rdm_drift(X, Y[order]) > 0.85

        assert sim.cka_linear(X, Y) > 0.9
        assert sim.cka_linear(X, Y[order]) < 0.25
        assert sim.cka_debiased(X, Y) > 0.9
        assert abs(sim.cka_debiased(X, Y[order])) < 0.15
        assert sim.procrustes_similarity(X, Y) > 0.9
        assert sim.procrustes_similarity(X, Y[order]) < 0.35

    def test_one_sided_ids_rejected_for_both_sides_and_estimators(self):
        sig_a, sig_b, _, _ = _coupled_replicates(n_samples=20, seed=34)
        ids = np.arange(20)

        with pytest.raises(ValueError, match="provided together"):
            shesha.replicate_stability(sig_a, sig_b, ids_a=ids)
        with pytest.raises(ValueError, match="provided together"):
            shesha.replicate_stability(sig_a, sig_b, ids_b=ids)
        with pytest.raises(ValueError, match="provided together"):
            shesha.anchor_profile_stability(sig_a, sig_b, anchor_ids=[0, 1], ids_a=ids)
        with pytest.raises(ValueError, match="provided together"):
            shesha.anchor_profile_stability(sig_a, sig_b, anchor_ids=[0, 1], ids_b=ids)

    @pytest.mark.parametrize(
        "bad_selection",
        [
            ["obs_0", "obs_1"],
            [0.0, 1.0],
            [True, False],
        ],
    )
    def test_non_integer_anchor_or_probe_positions_without_ids_rejected(self, bad_selection):
        sig_a, sig_b, _, _ = _coupled_replicates(n_samples=12, seed=35)
        with pytest.raises(ValueError, match="integer row indices"):
            shesha.anchor_profile_stability(sig_a, sig_b, anchor_ids=bad_selection)
        with pytest.raises(ValueError, match="integer row indices"):
            shesha.anchor_profile_stability(
                sig_a, sig_b, anchor_ids=[0, 1], probe_ids=bad_selection
            )

    def test_mismatched_lengths_and_non_1d_ids_rejected(self):
        sig_a, sig_b, _, _ = _coupled_replicates(n_samples=15, seed=36)
        with pytest.raises(ValueError, match="same number of samples"):
            shesha.replicate_stability(sig_a, sig_b[:-1])
        with pytest.raises(ValueError, match="must match number of samples"):
            shesha.replicate_stability(sig_a, sig_b, ids_a=np.arange(14), ids_b=np.arange(15))
        with pytest.raises(ValueError, match="must match number of samples"):
            shesha.replicate_stability(sig_a, sig_b, ids_a=np.arange(15), ids_b=np.arange(14))
        with pytest.raises(ValueError, match="1-dimensional"):
            shesha.replicate_stability(
                sig_a, sig_b, ids_a=np.arange(30).reshape(15, 2), ids_b=np.arange(15)
            )
        with pytest.raises(ValueError, match="1-dimensional"):
            shesha.replicate_stability(
                sig_a, sig_b, ids_a=pd.DataFrame({"id": np.arange(15)}), ids_b=np.arange(15)
            )


# =============================================================================
# 3. Identical replicates score 1
# =============================================================================


class TestIdenticalReplicates:
    @pytest.mark.parametrize("metric", METRICS)
    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_identical_replicates_score_exactly_one(self, metric, method):
        X, _, _, _ = _coupled_replicates(n_samples=60, seed=40)

        rep = shesha.replicate_stability(
            X, X, metric=metric, method=method, n_bootstrap_ci=20, seed=1, return_type="result"
        )
        assert rep.estimate == pytest.approx(1.0, abs=1e-12)
        assert rep.data_ci_low == pytest.approx(1.0, abs=1e-12)
        assert rep.data_ci_high == pytest.approx(1.0, abs=1e-12)
        assert rep.monte_carlo_se == 0.0

        anc = shesha.anchor_profile_stability(
            X, X, anchor_ids=np.arange(10), metric=metric, method=method, return_type="result"
        )
        assert anc.estimate == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(anc.component_scores, 1.0, atol=1e-12)

    def test_identical_replicates_reordered_with_ids_score_one(self):
        X, _, _, _ = _coupled_replicates(n_samples=50, seed=41)
        ids = np.array([f"sample_{i}" for i in range(50)])
        perm = np.random.default_rng(42).permutation(50)

        assert shesha.replicate_stability(X, X[perm], ids_a=ids, ids_b=ids[perm]) == pytest.approx(
            1.0, abs=1e-12
        )
        assert shesha.anchor_profile_stability(
            X, X[perm], anchor_ids=ids[:8], ids_a=ids, ids_b=ids[perm]
        ) == pytest.approx(1.0, abs=1e-12)

    def test_paired_similarity_metrics_score_one_and_drift_zero(self):
        X, _, _, _ = _coupled_replicates(n_samples=60, seed=43)
        assert shesha.rdm_similarity(X, X) == pytest.approx(1.0, abs=1e-12)
        assert sim.rdm_similarity(X, X) == pytest.approx(1.0, abs=1e-12)
        assert shesha.rdm_drift(X, X) == pytest.approx(0.0, abs=1e-12)
        assert sim.cka_linear(X, X) == pytest.approx(1.0, abs=1e-12)
        assert sim.cka_debiased(X, X) == pytest.approx(1.0, abs=1e-12)
        assert sim.procrustes_similarity(X, X) == pytest.approx(1.0, abs=1e-12)

    def test_exact_geometric_invariances_score_one(self):
        X, _, _, _ = _coupled_replicates(n_samples=50, n_features_a=16, seed=44)
        Q = _random_orthogonal(16, seed=45)
        X_rot = X @ Q
        scales = np.random.default_rng(46).uniform(0.5, 4.0, size=(50, 1))

        # Orthogonal rotation preserves Euclidean distances, Gram matrices, and Procrustes.
        assert shesha.replicate_stability(X, X_rot, metric="euclidean") == pytest.approx(
            1.0, abs=1e-12
        )
        assert shesha.anchor_profile_stability(
            X, X_rot, anchor_ids=np.arange(8), metric="euclidean"
        ) == pytest.approx(1.0, abs=1e-12)
        assert sim.cka_linear(X, X_rot) == pytest.approx(1.0, abs=1e-12)
        assert sim.cka_debiased(X, X_rot) == pytest.approx(1.0, abs=1e-12)
        assert sim.procrustes_similarity(X, X_rot) == pytest.approx(1.0, abs=1e-12)

        # Positive per-sample scaling preserves cosine distances.
        assert shesha.replicate_stability(X, X * scales, metric="cosine") == pytest.approx(
            1.0, abs=1e-12
        )


# =============================================================================
# 4. Increasing noise degrades scores monotonically
# =============================================================================


class TestMonotonicNoiseDegradation:
    NOISE_LEVELS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)

    @pytest.mark.parametrize("metric", METRICS)
    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_replicate_stability_degrades_monotonically(self, metric, method):
        sig_a, _, _, eps_b = _coupled_replicates(
            n_samples=120, n_latent=6, n_features_a=30, n_features_b=30, seed=50
        )
        scores = [
            shesha.replicate_stability(sig_a, sig_a + sigma * eps_b, metric=metric, method=method)
            for sigma in self.NOISE_LEVELS
        ]
        assert scores[0] == pytest.approx(1.0, abs=1e-12)
        assert all(a > b for a, b in zip(scores, scores[1:])), f"Non-monotonic: {scores}"

    @pytest.mark.parametrize("metric", METRICS)
    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_anchor_profile_stability_degrades_monotonically(self, metric, method):
        sig_a, _, _, eps_b = _coupled_replicates(
            n_samples=120, n_latent=6, n_features_a=30, n_features_b=30, seed=51
        )
        anchors = np.arange(15)
        scores = [
            shesha.anchor_profile_stability(
                sig_a, sig_a + sigma * eps_b, anchor_ids=anchors, metric=metric, method=method
            )
            for sigma in self.NOISE_LEVELS
        ]
        assert scores[0] == pytest.approx(1.0, abs=1e-12)
        assert all(a > b for a, b in zip(scores, scores[1:])), f"Non-monotonic: {scores}"

    def test_paired_similarity_decreases_and_drift_increases_monotonically(self):
        sig_a, _, _, eps_b = _coupled_replicates(
            n_samples=120, n_latent=6, n_features_a=24, n_features_b=24, seed=52
        )
        for func in (
            shesha.rdm_similarity,
            sim.cka_linear,
            sim.cka_debiased,
            sim.procrustes_similarity,
        ):
            scores = [func(sig_a, sig_a + sigma * eps_b) for sigma in self.NOISE_LEVELS]
            assert scores[0] == pytest.approx(1.0, abs=1e-10)
            assert all(
                a > b for a, b in zip(scores, scores[1:])
            ), f"{func.__name__} non-monotonic: {scores}"

        drifts = [shesha.rdm_drift(sig_a, sig_a + sigma * eps_b) for sigma in self.NOISE_LEVELS]
        assert drifts[0] == pytest.approx(0.0, abs=1e-12)
        assert all(a < b for a, b in zip(drifts, drifts[1:])), f"Drift non-monotonic: {drifts}"

    def test_feature_split_degrades_monotonically_with_independent_noise(self):
        sig, _, eps, _ = _coupled_replicates(
            n_samples=100, n_latent=5, n_features_a=64, n_features_b=1, seed=53
        )
        scores = [
            shesha.feature_split(sig + sigma * eps, n_splits=40, seed=320)
            for sigma in (0.0, 0.2, 0.8, 2.0, 6.0)
        ]
        assert all(a > b for a, b in zip(scores, scores[1:])), f"Non-monotonic: {scores}"


# =============================================================================
# 5. Duplicate observations, ties, and missing IDs behave explicitly
# =============================================================================


class TestDuplicatesTiesAndMissingIds:
    # --- Duplicate observations ---

    @pytest.mark.parametrize("metric", METRICS)
    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_partial_duplicate_observations_match_reference_explicitly(self, metric, method):
        rng = np.random.default_rng(60)
        X_a = rng.standard_normal((24, 10))
        X_b = X_a + 0.25 * rng.standard_normal((24, 10))
        # Introduce distinct observations with identical feature vectors.
        X_a[1] = X_a[0]
        X_a[5] = X_a[4]
        X_b[1] = X_b[0]
        X_b[5] = X_b[4]

        # Identical replicates with duplicate rows still score exactly 1.0.
        assert shesha.replicate_stability(X_a, X_a, metric=metric, method=method) == pytest.approx(
            1.0, abs=1e-12
        )

        # Noisy replicates include the distinct-observation zero distances in the RDM.
        got = shesha.replicate_stability(X_a, X_b, metric=metric, method=method)
        rdm_a, rdm_b = pdist(X_a, metric=metric), pdist(X_b, metric=metric)
        expected = (
            spearmanr(rdm_a, rdm_b).correlation
            if method == "spearman"
            else pearsonr(rdm_a, rdm_b)[0]
        )
        assert got == pytest.approx(expected, abs=1e-12)

    def test_all_duplicate_observations_return_nan_and_explicit_warnings(self):
        base = np.array([1.0, -2.0, 3.0, 0.5, -1.5])
        X_const = np.tile(base, (12, 1))

        for metric in ("euclidean", "cosine"):
            res = shesha.replicate_stability(X_const, X_const, metric=metric, return_type="result")
            assert np.isnan(res.estimate)
            assert any("constant pairwise distances" in w for w in res.warnings)

            anc = shesha.anchor_profile_stability(
                X_const, X_const, anchor_ids=[0, 1, 2], metric=metric, return_type="result"
            )
            assert np.isnan(anc.estimate)
            assert anc.metadata["n_valid_anchors"] == 0
            assert any("3 of 3 anchors had an unestimable profile" in w for w in anc.warnings)

        # Constant rows under correlation distance have zero variance -> undefined distances.
        X_flat = np.ones((10, 5))
        with pytest.raises(ValueError, match="Undefined distances"):
            shesha.replicate_stability(X_flat, X_flat, metric="correlation")
        prop = shesha.replicate_stability(
            X_flat, X_flat, metric="correlation", nan_policy="propagate", return_type="result"
        )
        assert np.isnan(prop.estimate)
        assert PROPAGATED_WARNING in prop.warnings

    def test_duplicate_ids_explicitly_rejected_everywhere(self):
        X_a, X_b, _, _ = _coupled_replicates(n_samples=10, seed=61)
        good_ids = list(range(10))
        dup_int = [0, 0, 2, 3, 4, 5, 6, 7, 8, 9]
        dup_numeric_equiv = [0, 0.0, 2, 3, 4, 5, 6, 7, 8, 9]
        dup_series = pd.Series(["a", "a", "c", "d", "e", "f", "g", "h", "i", "j"])

        for bad in (dup_int, dup_numeric_equiv, dup_series):
            with pytest.raises(ValueError, match="duplicate identifiers"):
                shesha.replicate_stability(X_a, X_b, ids_a=bad, ids_b=good_ids)
            with pytest.raises(ValueError, match="duplicate identifiers"):
                shesha.replicate_stability(X_a, X_b, ids_a=good_ids, ids_b=bad)

        with pytest.raises(ValueError, match="duplicates"):
            shesha.anchor_profile_stability(X_a, X_b, anchor_ids=[0, 0, 1])
        with pytest.raises(ValueError, match="duplicates"):
            shesha.anchor_profile_stability(X_a, X_b, anchor_ids=[0], probe_ids=[1, 2, 2, 3])

    # --- Distance ties ---

    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_partial_distance_ties_match_scipy_reference(self, method):
        # 3-D binary hypercube vertices: only 3 distinct Euclidean distances (1, sqrt(2), sqrt(3))
        # across all 28 pairs -> heavy partial ties, non-constant RDM.
        cube = np.array(
            [[i, j, k] for i in (0.0, 1.0) for j in (0.0, 1.0) for k in (0.0, 1.0)],
            dtype=float,
        )
        cube_b = cube.copy()
        cube_b[:, 0] *= 2.0  # anisotropic stretch preserves many ties while altering rank order

        assert shesha.replicate_stability(
            cube, cube, metric="euclidean", method=method
        ) == pytest.approx(1.0, abs=1e-12)

        got_rep = shesha.replicate_stability(cube, cube_b, metric="euclidean", method=method)
        d_a, d_b = pdist(cube, metric="euclidean"), pdist(cube_b, metric="euclidean")
        ref_rep = spearmanr(d_a, d_b).correlation if method == "spearman" else pearsonr(d_a, d_b)[0]
        assert got_rep == pytest.approx(ref_rep, abs=1e-12)

        # Anchor profile with partial ties also matches scipy average-rank / Pearson reference.
        anchors, probes = np.array([0, 7]), np.array([1, 2, 3, 4, 5, 6])
        got_anc = shesha.anchor_profile_stability(
            cube,
            cube_b,
            anchor_ids=anchors,
            probe_ids=probes,
            metric="euclidean",
            method=method,
            return_type="result",
        )
        D_a = cdist(cube[anchors], cube[probes], metric="euclidean")
        D_b = cdist(cube_b[anchors], cube_b[probes], metric="euclidean")
        ref_per_anchor = [
            (
                spearmanr(D_a[r], D_b[r]).correlation
                if method == "spearman"
                else pearsonr(D_a[r], D_b[r])[0]
            )
            for r in range(2)
        ]
        np.testing.assert_allclose(got_anc.component_scores, ref_per_anchor, atol=1e-12)
        assert got_anc.estimate == pytest.approx(np.mean(ref_per_anchor), abs=1e-12)

    @pytest.mark.parametrize("metric", ("euclidean", "cosine"))
    @pytest.mark.parametrize("method", CORR_METHODS)
    def test_complete_ties_equidistant_simplex_behave_explicitly(self, metric, method):
        # Standard basis vectors: every pair has identical non-zero distance (100% ties).
        simplex = np.eye(6)
        res = shesha.replicate_stability(
            simplex,
            simplex,
            metric=metric,
            method=method,
            n_bootstrap_ci=10,
            seed=0,
            return_type="result",
        )
        assert np.isnan(res.estimate)
        assert res.n_bootstraps == 0
        assert any("constant pairwise distances" in w for w in res.warnings)
        assert any("unestimable" in w for w in res.warnings)

        # Documented rdm_similarity / rdm_drift contract on constant RDMs.
        assert shesha.rdm_similarity(simplex, simplex, metric=metric, method=method) == 0.0
        assert shesha.rdm_drift(simplex, simplex, metric=metric, method=method) == 1.0

    def test_anchor_profile_excludes_only_equidistant_tied_anchors(self):
        # Origin is equidistant (distance 1.0) from all 6 unit-axis probes -> 100% tied profile.
        # Second anchor [2, 0.5, 0, ...] has varied distances to probes -> estimable (1.0).
        probes = np.eye(6)
        equidistant_anchor = np.zeros((1, 6))
        informative_anchor = np.array([[2.0, 0.5, -0.5, 1.0, -1.5, 0.25]])
        X = np.vstack([equidistant_anchor, informative_anchor, probes])

        res = shesha.anchor_profile_stability(
            X,
            X,
            anchor_ids=[0, 1],
            probe_ids=np.arange(2, 8),
            metric="euclidean",
            return_type="result",
        )
        assert np.isnan(res.component_scores[0])
        assert res.component_scores[1] == pytest.approx(1.0, abs=1e-12)
        assert res.estimate == pytest.approx(1.0, abs=1e-12)
        assert res.metadata["n_valid_anchors"] == 1
        assert any("1 of 2 anchors had an unestimable profile" in w for w in res.warnings)

    # --- Missing IDs ---

    @pytest.mark.parametrize(
        "bad_ids",
        [
            [0, 1, None, 3, 4, 5],
            [0.0, 1.0, np.nan, 3.0, 4.0, 5.0],
            ["s0", "s1", np.nan, "s3", "s4", "s5"],  # mixed str + np.nan list!
            [0, 1, pd.NA, 3, 4, 5],
            np.array([0.0, 1.0, np.nan, 3.0, 4.0, 5.0]),
            np.array(["s0", None, "s2", "s3", "s4", "s5"], dtype=object),
            np.array(
                ["2026-01-01", "2026-01-02", "NaT", "2026-01-04", "2026-01-05", "2026-01-06"],
                dtype="datetime64[D]",
            ),
            pd.Series([0, 1, pd.NA, 3, 4, 5], dtype="Int64"),
            pd.Series(["s0", None, "s2", "s3", "s4", "s5"], dtype="string"),
            pd.Index([0.0, np.nan, 2.0, 3.0, 4.0, 5.0]),
            pd.MultiIndex.from_tuples(
                [("a", 0), ("a", 1), ("a", None), ("b", 0), ("b", 1), ("b", 2)]
            ),
        ],
        ids=[
            "list_none",
            "list_float_nan",
            "list_str_nan",
            "list_pd_na",
            "ndarray_float_nan",
            "ndarray_obj_none",
            "ndarray_datetime_nat",
            "series_nullable_int_na",
            "series_string_none",
            "index_float_nan",
            "multiindex_level_none",
        ],
    )
    def test_null_or_na_ids_rejected_across_all_containers(self, bad_ids):
        X_a, X_b, _, _ = _coupled_replicates(n_samples=6, seed=62)
        valid_ids = [f"s{i}" for i in range(6)]

        with pytest.raises(ValueError, match="missing values"):
            shesha.replicate_stability(X_a, X_b, ids_a=bad_ids, ids_b=bad_ids)
        with pytest.raises(ValueError, match="missing values"):
            shesha.replicate_stability(X_a, X_b, ids_a=bad_ids, ids_b=valid_ids)
        with pytest.raises(ValueError, match="missing values"):
            shesha.replicate_stability(X_a, X_b, ids_a=valid_ids, ids_b=bad_ids)

    @pytest.mark.parametrize(
        "bad_selection",
        [
            [0, None],
            [0.0, np.nan],
            ["s0", np.nan],
            [0, pd.NA],
            pd.Series([0, pd.NA], dtype="Int64"),
        ],
    )
    def test_null_or_na_anchor_and_probe_ids_rejected(self, bad_selection):
        X_a, X_b, _, _ = _coupled_replicates(n_samples=8, seed=63)
        ids = [f"s{i}" for i in range(8)]
        with pytest.raises(ValueError, match="missing values"):
            shesha.anchor_profile_stability(
                X_a, X_b, anchor_ids=bad_selection, ids_a=ids, ids_b=ids
            )
        with pytest.raises(ValueError, match="missing values"):
            shesha.anchor_profile_stability(
                X_a, X_b, anchor_ids=["s0"], probe_ids=bad_selection, ids_a=ids, ids_b=ids
            )

    def test_missing_membership_ids_report_exact_discrepancies(self):
        X_a, X_b, _, _ = _coupled_replicates(n_samples=10, seed=64)
        ids_a = [f"obs_{i}" for i in range(10)]

        # Equal length, 2 IDs swapped out.
        ids_b_swapped = ids_a[:8] + ["extra_0", "extra_1"]
        with pytest.raises(ValueError, match="2 only in ids_a, 2 only in ids_b"):
            shesha.replicate_stability(X_a, X_b, ids_a=ids_a, ids_b=ids_b_swapped)

        # Unequal length, 1 observation missing from replicate B.
        with pytest.raises(ValueError, match="1 only in ids_a, 0 only in ids_b"):
            shesha.replicate_stability(X_a, X_b[:-1], ids_a=ids_a, ids_b=ids_a[:-1])

        # Missing anchor or probe ID not present in replicate IDs.
        with pytest.raises(ValueError, match="unknown identifier"):
            shesha.anchor_profile_stability(
                X_a, X_b, anchor_ids=["obs_0", "missing_id"], ids_a=ids_a, ids_b=ids_a
            )
        with pytest.raises(ValueError, match="unknown identifier"):
            shesha.anchor_profile_stability(
                X_a,
                X_b,
                anchor_ids=["obs_0"],
                probe_ids=["obs_1", "obs_2", "missing_probe"],
                ids_a=ids_a,
                ids_b=ids_a,
            )

        # Empty anchor_ids or probe_ids rejected explicitly.
        with pytest.raises(ValueError, match="non-empty"):
            shesha.anchor_profile_stability(X_a, X_b, anchor_ids=[])
        with pytest.raises(ValueError, match="non-empty"):
            shesha.anchor_profile_stability(X_a, X_b, anchor_ids=[0], probe_ids=[])

    @pytest.mark.parametrize(
        "bad_labels",
        [
            [0, 0, None, 1, 1, 1],
            [0.0, 0.0, np.nan, 1.0, 1.0, 1.0],
            ["ctrl", "ctrl", np.nan, "trt", "trt", "trt"],
            [0, 0, pd.NA, 1, 1, 1],
        ],
    )
    def test_missing_labels_rejected_in_plain_lists(self, bad_labels):
        X = np.random.default_rng(65).standard_normal((6, 4))
        with pytest.raises(ValueError, match="missing values"):
            shesha.variance_ratio(X, bad_labels)
