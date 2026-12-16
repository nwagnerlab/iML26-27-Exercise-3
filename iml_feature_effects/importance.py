"""Paired loss differences for fixed-model perturbations and learner refits."""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone

Perturbation = Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]


def marginal_permutation(features: Sequence[str]) -> Perturbation:
    """Permute a feature or move the columns of a group together from each donor row."""
    columns = list(features)

    def perturb(X, rng):
        changed = X.copy()
        changed[columns] = X[columns].iloc[rng.permutation(len(X))].to_numpy()
        return changed

    return perturb


def subgroup_permutation(features: Sequence[str], strata: Callable[[pd.DataFrame], pd.Series]) -> Perturbation:
    """Approximate conditional draws by shuffling donors within predefined strata."""
    columns = list(features)

    def perturb(X, rng):
        strata_key = strata(X)
        groups = strata_key.groupby(strata_key, dropna=False).indices
        donor = np.arange(len(strata_key))
        for positions in groups.values():
            donor[positions] = rng.permutation(positions)
        changed = X.copy()
        changed[columns] = X[columns].iloc[donor].to_numpy()
        return changed

    return perturb


def conditional_reconstruction(feature: str, reconstruct: Callable[[pd.DataFrame], np.ndarray]) -> Perturbation:
    """Plug in a reconstruction, an exact conditional draw only for an exact identity."""

    def perturb(X, rng):
        changed = X.copy()
        changed[feature] = reconstruct(X)
        return changed

    return perturb


def predictions(model, X, classification=False):
    return model.predict_proba(X) if classification else model.predict(X)


def observation_losses(y, prediction, classes=None, *, regression_loss=np.square):
    if classes is None:
        return regression_loss(np.asarray(y) - prediction)

    positions = pd.Index(classes).get_indexer(y)
    if (positions < 0).any():
        raise ValueError("Evaluation contains a class missing from the fitted model.")
    probability = prediction[np.arange(len(positions)), positions]
    return -np.log(np.clip(probability, np.finfo(prediction.dtype).eps, 1))


def prediction_changes(original, perturbed):
    """Return absolute regression changes or total variation between class probabilities."""
    difference = np.abs(perturbed - original)
    return difference if difference.ndim == 1 else difference.sum(axis=1) / 2


def paired_interval(differences, *, seed=0, draws=600, block_size=1):
    """Percentile interval from paired row or circular moving-block bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(differences)
    if not 1 <= block_size <= n:
        raise ValueError("Block size must be between one and the number of observations.")
    offsets = np.arange(block_size)
    means = np.empty(draws)
    blocks = (n + block_size - 1) // block_size
    for draw in range(draws):
        starts = rng.integers(n, size=blocks)
        positions = ((starts[:, None] + offsets) % n).ravel()[:n]
        means[draw] = differences[positions].mean()
    return np.quantile(means, [0.025, 0.975])


def perturbation_importance(
    model,
    X,
    y,
    perturb: Perturbation,
    *,
    classification=False,
    repeats=30,
    seed=0,
    block_size=1,
    regression_loss=np.square,
):
    """Evaluate marginal PFI or CFI according to the supplied perturbation rule."""
    rng = np.random.default_rng(seed)
    original = predictions(model, X, classification)
    classes = model.classes_ if classification else None
    original_loss = observation_losses(y, original, classes, regression_loss=regression_loss)
    differences = np.empty((repeats, len(X)))
    sensitivity = np.empty_like(differences)
    # Batch small draws to avoid starting prediction workers for every permutation.
    batch_size = max(1, 24_000 // len(X))
    for start in range(0, repeats, batch_size):
        stop = min(start + batch_size, repeats)
        changed = {}
        for repeat in range(start, stop):
            candidate = perturb(X, rng)
            if candidate.equals(X):
                differences[repeat] = 0
                sensitivity[repeat] = 0
            else:
                changed[repeat] = candidate
        if changed:
            batch_prediction = predictions(model, pd.concat(changed.values()), classification)
            for repeat, perturbed in zip(changed, batch_prediction.reshape((-1, *original.shape)), strict=True):
                losses = observation_losses(y, perturbed, classes, regression_loss=regression_loss)
                differences[repeat] = losses - original_loss
                sensitivity[repeat] = prediction_changes(original, perturbed)

    per_repeat = differences.mean(axis=1)
    per_row = differences.mean(axis=0)
    standard_deviation = per_repeat.std(ddof=1) if repeats > 1 else np.nan
    low, high = paired_interval(per_row, seed=seed, block_size=block_size)
    summary = {
        "baseline_loss": original_loss.mean(),
        "importance": per_row.mean(),
        "permutation_sd": standard_deviation,
        "monte_carlo_se": standard_deviation / np.sqrt(repeats),
        "ci_low": low,
        "ci_high": high,
        "sensitivity": sensitivity.mean(),
        "changed_pct": (sensitivity > 1e-10).mean() * 100,
        "repeats": repeats,
        "block_size": block_size,
    }
    return summary, per_row


def fit_loco(model, X_train, y_train, features: Sequence[str]):
    """Train a fresh copy of the full learner with one or more columns absent."""
    return clone(model).fit(X_train.drop(columns=list(features)), y_train)


def score_loco(
    full,
    reduced,
    X,
    y,
    features: Sequence[str],
    *,
    classification=False,
    seed=0,
    block_size=1,
    regression_loss=np.square,
):
    """Score paired full and reduced models on the same evaluation observations."""
    classes = full.classes_ if classification else None
    if classification and not np.array_equal(classes, reduced.classes_):
        raise ValueError("Full and reduced models must learn the same classes.")
    full_loss = observation_losses(y, predictions(full, X, classification), classes, regression_loss=regression_loss)
    reduced_prediction = predictions(reduced, X.drop(columns=list(features)), classification)
    reduced_loss = observation_losses(y, reduced_prediction, classes, regression_loss=regression_loss)
    differences = reduced_loss - full_loss
    low, high = paired_interval(differences, seed=seed, block_size=block_size)
    return {
        "baseline_loss": full_loss.mean(),
        "reduced_loss": reduced_loss.mean(),
        "importance": differences.mean(),
        "ci_low": low,
        "ci_high": high,
    }


def masking_effects(model, X, y, features, orders, percentages):
    observed = model.predict(X)
    masked = X.copy()
    masked[list(features)] = np.nan
    missing = model.predict(masked)
    baseline = np.abs(y.to_numpy() - observed)
    differences = np.abs(y.to_numpy() - missing) - baseline
    rows = []
    for percentage in percentages:
        count = round(len(X) * percentage / 100)
        positions = orders[:, :count]
        delta = differences[positions].sum(axis=1) / len(X)
        rows.append(
            {
                "percent": percentage,
                "masked_rows": count,
                "test_rows": len(X),
                "baseline_mae": baseline.mean(),
                "delta_mae": delta.mean(),
            }
        )
    return rows
