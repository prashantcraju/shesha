"""
Positional pandas DataFrame and Series input support across public estimators.
"""

import numpy as np
import pandas as pd
import pytest

import shesha
from shesha import bio, sim


def _make_df(arr: np.ndarray, prefix: str = "f", index=None) -> pd.DataFrame:
    cols = [f"{prefix}{i}" for i in range(arr.shape[1])]
    if index is None:
        index = [f"obs_{i}" for i in range(arr.shape[0])]
    return pd.DataFrame(arr, columns=cols, index=index)


@pytest.fixture
def single_data():
    rng = np.random.default_rng(11)
    X = rng.standard_normal((60, 12))
    return X, _make_df(X)


@pytest.fixture
def paired_data():
    rng = np.random.default_rng(12)
    X = rng.standard_normal((60, 12))
    Y = X @ rng.standard_normal((12, 10)) + 0.4 * rng.standard_normal((60, 10))
    Y_same = X @ rng.standard_normal((12, 12)) + 0.4 * rng.standard_normal((60, 12))
    # Deliberately different index labels to verify positional behavior.
    df_x = _make_df(X, prefix="x", index=[f"a_{i}" for i in range(60)])
    df_y = _make_df(Y, prefix="y", index=[f"b_{i}" for i in range(60)])
    df_y_same = _make_df(Y_same, prefix="z", index=[f"c_{i}" for i in range(60)])
    return X, Y, Y_same, df_x, df_y, df_y_same


@pytest.fixture
def labeled_data():
    rng = np.random.default_rng(13)
    X = rng.standard_normal((60, 10))
    y_int = np.repeat([0, 1], 30)
    X[y_int == 1] += 1.0
    df_x = _make_df(X, index=[f"row_{i}" for i in range(60)])
    s_int = pd.Series(y_int, index=df_x.index, name="label")
    s_str = pd.Series(
        ["ctrl" if v == 0 else "trt" for v in y_int],
        index=df_x.index,
        dtype="string",
    )
    s_cat = pd.Series(
        pd.Categorical(["ctrl" if v == 0 else "trt" for v in y_int]),
        index=df_x.index,
    )
    return X, y_int, df_x, s_int, s_str, s_cat


class TestDataFrameEquivalence:
    def test_compute_rdm_and_participation_ratio(self, single_data):
        X, df_x = single_data
        np.testing.assert_allclose(shesha.compute_rdm(df_x), shesha.compute_rdm(X))
        assert shesha.participation_ratio(df_x) == pytest.approx(shesha.participation_ratio(X))
        res_arr = shesha.participation_ratio(X, n_bootstrap_ci=15, seed=0, return_type="result")
        res_df = shesha.participation_ratio(df_x, n_bootstrap_ci=15, seed=0, return_type="result")
        assert res_df == res_arr

    def test_feature_split_single_list_and_result(self, single_data):
        X, df_x = single_data
        assert shesha.feature_split(df_x, n_splits=10, seed=5) == pytest.approx(
            shesha.feature_split(X, n_splits=10, seed=5)
        )
        list_scores = shesha.feature_split([df_x, df_x * 2.0], n_splits=8, seed=5)
        arr_scores = shesha.feature_split([X, X * 2.0], n_splits=8, seed=5)
        assert list_scores == pytest.approx(arr_scores)

        ci_arr = shesha.feature_split(X, n_splits=6, seed=5, n_bootstrap_ci=10)
        ci_df = shesha.feature_split(df_x, n_splits=6, seed=5, n_bootstrap_ci=10)
        assert ci_df == ci_arr

        res_arr = shesha.feature_split(
            X, n_splits=6, seed=5, n_bootstrap_ci=10, return_type="result"
        )
        res_df = shesha.feature_split(
            df_x, n_splits=6, seed=5, n_bootstrap_ci=10, return_type="result"
        )
        assert res_df == res_arr

    def test_supervised_metrics_with_dataframe_and_series_labels(self, labeled_data):
        X, y_int, df_x, s_int, s_str, s_cat = labeled_data
        for y_labels in (y_int, s_int, s_str, s_cat):
            assert shesha.variance_ratio(df_x, y_labels) == pytest.approx(
                shesha.variance_ratio(X, y_int)
            )
            assert shesha.supervised_alignment(df_x, y_labels, seed=2) == pytest.approx(
                shesha.supervised_alignment(X, y_int, seed=2)
            )
            assert shesha.class_separation_ratio(
                df_x, y_labels, n_bootstrap=5, seed=2
            ) == pytest.approx(shesha.class_separation_ratio(X, y_int, n_bootstrap=5, seed=2))
            assert shesha.lda_stability(df_x, y_labels, n_bootstrap=5, seed=2) == pytest.approx(
                shesha.lda_stability(X, y_int, n_bootstrap=5, seed=2)
            )

        res_arr = shesha.variance_ratio(X, y_int, n_bootstrap_ci=10, seed=1, return_type="result")
        res_df = shesha.variance_ratio(df_x, s_int, n_bootstrap_ci=10, seed=1, return_type="result")
        assert res_df == res_arr

    def test_paired_and_similarity_metrics_positional(self, paired_data):
        X, Y, Y_same, df_x, df_y, df_y_same = paired_data
        assert shesha.rdm_similarity(df_x, df_y) == pytest.approx(shesha.rdm_similarity(X, Y))
        assert shesha.rdm_drift(df_x, df_y) == pytest.approx(shesha.rdm_drift(X, Y))
        assert shesha.procrustes_disparity(df_x, df_y) == pytest.approx(
            shesha.procrustes_disparity(X, Y)
        )
        assert shesha.procrustes_disparity(df_x, df_y_same) == pytest.approx(
            shesha.procrustes_disparity(X, Y_same)
        )
        assert sim.rdm_similarity(df_x, df_y) == pytest.approx(sim.rdm_similarity(X, Y))
        assert sim.cka_linear(df_x, df_y) == pytest.approx(sim.cka_linear(X, Y))
        assert sim.cka_debiased(df_x, df_y) == pytest.approx(sim.cka_debiased(X, Y))
        assert sim.cka(df_x, df_y, debiased=True) == pytest.approx(sim.cka(X, Y, debiased=True))
        assert sim.procrustes_similarity(df_x, df_y_same) == pytest.approx(
            sim.procrustes_similarity(X, Y_same)
        )
        assert sim.procrustes_disparity(df_x, df_y) == pytest.approx(sim.procrustes_disparity(X, Y))

        res_arr = sim.cka_linear(X, Y, n_bootstrap_ci=12, seed=4, return_type="result")
        res_df = sim.cka_linear(df_x, df_y, n_bootstrap_ci=12, seed=4, return_type="result")
        assert res_df == res_arr

        pd_arr = shesha.procrustes_disparity(X, Y, n_bootstrap_ci=12, seed=4, return_type="result")
        pd_df = shesha.procrustes_disparity(
            df_x, df_y, n_bootstrap_ci=12, seed=4, return_type="result"
        )
        assert pd_df == pd_arr

    def test_replicate_metrics_with_dataframe_and_index_ids(self, paired_data):
        X, Y, _, df_x, df_y, _ = paired_data
        assert shesha.replicate_stability(df_x, df_y) == pytest.approx(
            shesha.replicate_stability(X, Y)
        )
        # Explicit ID alignment using DataFrame.index still works as expected.
        perm = np.random.default_rng(7).permutation(len(df_x))
        df_y_perm = pd.DataFrame(Y[perm], index=df_x.index[perm])
        aligned = shesha.replicate_stability(
            df_x, df_y_perm, ids_a=df_x.index, ids_b=df_y_perm.index
        )
        assert aligned == pytest.approx(shesha.replicate_stability(X, Y))

        anchors = df_x.index[:10]
        anchor_score = shesha.anchor_profile_stability(
            df_x, df_y_perm, anchor_ids=anchors, ids_a=df_x.index, ids_b=df_y_perm.index
        )
        assert anchor_score == pytest.approx(
            shesha.anchor_profile_stability(X, Y, anchor_ids=np.arange(10))
        )

    def test_bio_metrics_with_dataframes(self):
        rng = np.random.default_rng(14)
        X_ctrl = rng.standard_normal((50, 8))
        X_pert = X_ctrl[:40] + 1.2 + 0.2 * rng.standard_normal((40, 8))
        df_ctrl = _make_df(X_ctrl, index=[f"c_{i}" for i in range(50)])
        df_pert = _make_df(X_pert, index=[f"p_{i}" for i in range(40)])

        assert bio.perturbation_coherence(df_ctrl, df_pert, seed=3) == pytest.approx(
            bio.perturbation_coherence(X_ctrl, X_pert, seed=3)
        )
        assert bio.perturbation_effect_size(df_ctrl, df_pert) == pytest.approx(
            bio.perturbation_effect_size(X_ctrl, X_pert)
        )
        res_arr = bio.perturbation_effect_size(
            X_ctrl, X_pert, n_bootstrap_ci=12, seed=3, return_type="result"
        )
        res_df = bio.perturbation_effect_size(
            df_ctrl, df_pert, n_bootstrap_ci=12, seed=3, return_type="result"
        )
        assert res_df == res_arr

    def test_subsample_convergence_with_dataframes(self, labeled_data):
        X, y_int, df_x, s_int, _, _ = labeled_data
        d_arr = shesha.subsample_convergence(
            shesha.variance_ratio, X, y_int, stratify=y_int, n_resamples=10, resample_seed=0
        )
        d_df = shesha.subsample_convergence(
            shesha.variance_ratio, df_x, s_int, stratify=s_int, n_resamples=10, resample_seed=0
        )
        assert d_df == d_arr

    def test_profile_measurements_with_dataframes(self, single_data):
        X, df_x = single_data
        assert shesha.spectral_profile(df_x) == shesha.spectral_profile(X)
        assert shesha.rotation_profile(
            df_x, n_rotations=4, n_splits=6, seed=0
        ) == shesha.rotation_profile(X, n_rotations=4, n_splits=6, seed=0)
        assert shesha.feature_permutation_null(
            df_x, n_permutations=4, n_splits=6, seed=0
        ) == shesha.feature_permutation_null(X, n_permutations=4, n_splits=6, seed=0)
        assert shesha.diagnostic_report(
            df_x, methods="fast", n_splits=6, seed=0
        ) == shesha.diagnostic_report(X, methods="fast", n_splits=6, seed=0)

    def test_nullable_pandas_dtypes(self):
        rng = np.random.default_rng(15)
        raw = rng.integers(-5, 6, size=(30, 8))
        df = pd.DataFrame(
            {
                f"c{i}": pd.Series(raw[:, i], dtype="Int64" if i % 2 == 0 else "Float64")
                for i in range(8)
            }
        )
        assert shesha.participation_ratio(df) == pytest.approx(
            shesha.participation_ratio(raw.astype(float))
        )
        assert shesha.feature_split(df, n_splits=6, seed=1) == pytest.approx(
            shesha.feature_split(raw.astype(float), n_splits=6, seed=1)
        )

    def test_column_major_dataframe_matches_c_contiguous_ndarray(self, single_data):
        from shesha._validate import as_2d_array

        X, _ = single_data
        # Column-wise dict construction yields Fortran-order blocks on pandas 2.x/3.x.
        df_col = pd.DataFrame({f"f{j}": X[:, j] for j in range(X.shape[1])})
        arr = as_2d_array(df_col)
        assert arr.flags["C_CONTIGUOUS"]
        assert shesha.spectral_profile(df_col) == shesha.spectral_profile(X)


class TestDataFrameValidationErrors:
    def test_non_numeric_column_raises_clear_error(self):
        df = pd.DataFrame(
            {
                "f0": [1.0, 2.0, 3.0, 4.0],
                "label": ["a", "b", "c", "d"],
                "f1": [0.5, 1.5, 2.5, 3.5],
            }
        )
        with pytest.raises(ValueError, match="non-numeric column.*'label'"):
            shesha.participation_ratio(df)

    def test_complex_column_rejected(self):
        df = pd.DataFrame({"a": [1 + 2j, 3 + 4j], "b": [1.0, 2.0]})
        with pytest.raises(ValueError, match="non-numeric column"):
            shesha.participation_ratio(df)

    def test_pd_na_in_nullable_column_raises_value_error(self):
        df = pd.DataFrame(
            {
                "a": pd.Series([1.0, pd.NA, 3.0, 4.0], dtype="Float64"),
                "b": pd.Series([1, 2, 3, 4], dtype="Int64"),
            }
        )
        with pytest.raises(ValueError, match="finite"):
            shesha.participation_ratio(df)

    def test_series_passed_as_2d_matrix_raises(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0])
        with pytest.raises(ValueError, match="2-dimensional"):
            shesha.participation_ratio(s)

    def test_dataframe_passed_as_labels_raises(self):
        df = pd.DataFrame(np.random.default_rng(0).standard_normal((10, 4)))
        y_df = pd.DataFrame({"y": [0] * 5 + [1] * 5})
        with pytest.raises(ValueError, match="1-dimensional"):
            shesha.variance_ratio(df, y_df)

    def test_missing_value_in_series_labels_raises(self):
        df = pd.DataFrame(np.random.default_rng(0).standard_normal((6, 4)))
        y = pd.Series([0, 0, pd.NA, 1, 1, 1], dtype="Int64")
        with pytest.raises(ValueError, match="missing values"):
            shesha.variance_ratio(df, y)

    def test_perturbation_effect_size_validates_dataframe(self):
        df_bad = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
        df_good = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        with pytest.raises(ValueError, match="non-numeric column"):
            bio.perturbation_effect_size(df_bad, df_good)
