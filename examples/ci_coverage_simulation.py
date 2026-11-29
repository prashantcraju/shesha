"""
Coverage simulation for Shesha data intervals.

Draws repeated datasets from Gaussian models whose population values are known
in closed form and records how often each interval contains the population
value. Two intervals are compared for every metric:

- ``percentile``: the legacy dictionary bootstrap (rows drawn with
  replacement, percentile interval), returned when ``n_bootstrap_ci`` is set
  with the default ``return_type='float'``.
- ``half-sample``: the ``StabilityResult`` interval (half-samples drawn without
  replacement, rescaled and reflected around the estimate), returned with
  ``return_type='result'``.

"center - truth" is the mean interval midpoint minus the population value;
positive values mean the interval sits too high. "above" is the fraction of
intervals lying entirely above the population value.

Usage::

    python examples/ci_coverage_simulation.py                 # defaults
    python examples/ci_coverage_simulation.py --reps 500 --resamples 500
    python examples/ci_coverage_simulation.py --n 60 200 --metrics cka_linear
"""

import argparse
import time

import numpy as np

import shesha
from shesha import bio, sim

LATENT_DIM = 5
N_FEATURES = 30


def _paired_model():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((LATENT_DIM, N_FEATURES))
    rotation = np.linalg.qr(rng.standard_normal((N_FEATURES, N_FEATURES)))[0]
    B = A @ rotation + 0.7 * rng.standard_normal((LATENT_DIM, N_FEATURES))
    Sxx = A.T @ A + np.eye(N_FEATURES)
    Syy = B.T @ B + np.eye(N_FEATURES)
    Sxy = A.T @ B
    cka_truth = np.linalg.norm(Sxy, "fro") ** 2 / (
        np.linalg.norm(Sxx, "fro") * np.linalg.norm(Syy, "fro")
    )
    procrustes_truth = np.linalg.svd(Sxy, compute_uv=False).sum() / np.sqrt(
        np.trace(Sxx) * np.trace(Syy)
    )

    def draw(n, rng):
        Z = rng.standard_normal((n, LATENT_DIM))
        X = Z @ A + rng.standard_normal((n, N_FEATURES))
        Y = Z @ B + rng.standard_normal((n, N_FEATURES))
        return X, Y

    return draw, cka_truth, procrustes_truth


def _labeled_model(shift=0.4, n_classes=3, n_features=10):
    means = np.zeros((n_classes, n_features))
    means[1] += shift
    means[2] -= shift
    between = np.mean(np.sum((means - means.mean(axis=0)) ** 2, axis=1))
    truth = between / (between + n_features)

    def draw(n, rng):
        y = np.repeat(np.arange(n_classes), n // n_classes)
        return means[y] + rng.standard_normal((y.size, n_features)), y

    return draw, truth


def _population_model(n_features=20):
    shift = np.full(n_features, 0.15)

    def draw(n, rng):
        return rng.standard_normal((n, n_features)), shift + rng.standard_normal((n, n_features))

    return draw, float(np.linalg.norm(shift))


def build_cases():
    paired, cka_truth, procrustes_truth = _paired_model()
    labeled, vr_truth = _labeled_model()
    populations, effect_truth = _population_model()
    return {
        "cka_linear": (sim.cka_linear, paired, cka_truth, {}),
        "cka_debiased": (sim.cka_debiased, paired, cka_truth, {}),
        "procrustes_similarity": (sim.procrustes_similarity, paired, procrustes_truth, {}),
        "variance_ratio": (shesha.variance_ratio, labeled, vr_truth, {}),
        "perturbation_effect_size": (bio.perturbation_effect_size, populations, effect_truth, {}),
    }


def simulate(func, draw, truth, kwargs, n, reps, resamples, ci, seed=0):
    """Return ``{interval: (coverage, above, below, center - truth, width)}``."""
    intervals = {"percentile": [], "half-sample": []}
    for rep in range(reps):
        rng = np.random.default_rng([seed, n, rep])
        data = draw(n, rng)
        boot = func(*data, n_bootstrap_ci=resamples, ci=ci, seed=rep, **kwargs)
        intervals["percentile"].append((boot["ci_low"], boot["ci_high"]))
        result = func(
            *data, n_bootstrap_ci=resamples, ci=ci, seed=rep, return_type="result", **kwargs
        )
        intervals["half-sample"].append((result.data_ci_low, result.data_ci_high))
    summary = {}
    for name, bounds in intervals.items():
        bounds = np.asarray(bounds)
        low, high = bounds[:, 0], bounds[:, 1]
        summary[name] = (
            float(np.mean((low <= truth) & (truth <= high))),
            float(np.mean(low > truth)),
            float(np.mean(high < truth)),
            float(np.mean((low + high) / 2) - truth),
            float(np.mean(high - low)),
        )
    return summary


def main(argv=None):
    cases = build_cases()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, nargs="+", default=[60, 200])
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--resamples", type=int, default=200)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--metrics", nargs="+", choices=sorted(cases), default=sorted(cases))
    args = parser.parse_args(argv)

    print(f"Nominal level {args.ci:.0%}; {args.reps} datasets x {args.resamples} resamples")
    header = f"{'metric':26s} {'n':>5s} {'interval':12s} {'coverage':>8s} {'above':>6s}"
    print(header + f" {'below':>6s} {'center-truth':>13s} {'width':>7s}")
    for name in args.metrics:
        func, draw, truth, kwargs = cases[name]
        for n in args.n:
            start = time.time()
            summary = simulate(func, draw, truth, kwargs, n, args.reps, args.resamples, args.ci)
            for interval, (cover, above, below, offset, width) in summary.items():
                print(
                    f"{name:26s} {n:5d} {interval:12s} {cover:8.3f} {above:6.3f} {below:6.3f}"
                    f" {offset:+13.4f} {width:7.4f}"
                )
            print(f"{'':26s} ({time.time() - start:.0f}s, population value {truth:.4f})")


if __name__ == "__main__":
    main()
