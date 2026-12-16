from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from iml_feature_effects.data import load_auto_mpg
from iml_feature_effects.importance import (
    fit_loco,
    marginal_permutation,
    masking_effects,
    perturbation_importance,
    score_loco,
)
from iml_feature_effects.models import get_auto_mpg_models
from iml_feature_effects.visualization import (
    plot_importance,
    plot_masking,
    plot_paired_pfi,
    plot_performance,
    plot_rankings,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "auto_mpg" / "importance"
FEATURES = ("displacement", "weight", "horsepower", "cylinders")
GROUPS = {**{feature: [feature] for feature in FEATURES}, "all_four": list(FEATURES)}
SPLITS = 10
PERMUTATIONS = 30
MAE_TOLERANCE = 0.30
MASK_PERCENTAGES = (0, 10, 25, 50, 75, 100)


def evaluate_split(X, y, seed):
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=seed)
    complete = X_test[list(FEATURES)].notna().all(axis=1)
    rng = np.random.default_rng(seed)
    orders = np.array([rng.permutation(complete.sum()) for _ in range(PERMUTATIONS)])

    models = get_auto_mpg_models(seed)
    validation = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        validation[name] = mean_absolute_error(y_val, model.predict(X_val))
    best = min(validation.values())

    scores, pfi, loco, masking = [], [], [], []
    for name, model in models.items():
        gap = validation[name] - best
        run = {"split": seed, "model": name, "selected_on_validation": gap <= MAE_TOLERANCE}
        scores.append(
            {
                **run,
                "validation_mae": validation[name],
                "validation_gap": gap,
                "test_mae": mean_absolute_error(y_test, model.predict(X_test)),
            }
        )
        for feature, columns in GROUPS.items():
            row = {**run, "feature": feature}
            importance, _ = perturbation_importance(
                model,
                X_test,
                y_test,
                marginal_permutation(columns),
                repeats=PERMUTATIONS,
                seed=seed,
                regression_loss=np.abs,
            )
            pfi.append({**row, "delta_mae": importance["importance"], "mc_se": importance["monte_carlo_se"]})

            reduced = fit_loco(model, X_train, y_train, columns)
            removal = score_loco(model, reduced, X_test, y_test, columns, seed=seed, regression_loss=np.abs)
            loco.append({**row, "delta_mae": removal["importance"]})

            effects = masking_effects(model, X_test[complete], y_test[complete], columns, orders, MASK_PERCENTAGES)
            masking.extend({**row, **effect} for effect in effects)
    return scores, pfi, loco, masking


def compare_rankings(scores, pfi):
    rows = []
    ranks = pfi.pivot(index=["split", "model"], columns="feature", values="rank")[list(FEATURES)]
    for split, group in scores.groupby("split"):
        for first, second in combinations(group.itertuples(index=False), 2):
            left = ranks.loc[(split, first.model), :]
            right = ranks.loc[(split, second.model), :]
            top_left = left.index[left == left.min()]
            top_right = right.index[right == right.min()]
            test_gap = abs(first.test_mae - second.test_mae)
            rows.append(
                {
                    "split": split,
                    "model_1": first.model,
                    "model_2": second.model,
                    "selected_on_validation": first.selected_on_validation and second.selected_on_validation,
                    "required_tolerance": max(first.validation_gap, second.validation_gap),
                    "test_mae_1": first.test_mae,
                    "test_mae_2": second.test_mae,
                    "test_mae_gap": test_gap,
                    "similar_on_test": test_gap <= MAE_TOLERANCE,
                    "top_1": ", ".join(top_left),
                    "top_2": ", ".join(top_right),
                    "different_top": top_left.intersection(top_right).empty,
                    "spearman": left.corr(right),
                }
            )
    return pd.DataFrame(rows)


def tolerance_summary(scores, pairs):
    rows = []
    for tolerance in (0.15, MAE_TOLERANCE, 0.45):
        members = scores.loc[scores["validation_gap"] <= tolerance]
        shared = pairs.loc[pairs["required_tolerance"] <= tolerance]
        similar = shared.loc[shared["similar_on_test"]]
        rows.append(
            {
                "validation_tolerance": tolerance,
                "mean_set_size": len(members) / scores["split"].nunique(),
                "shared_pairs": len(shared),
                "similar_on_test": len(similar),
                "similar_but_different_top": similar["different_top"].sum(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    data = load_auto_mpg(ROOT / "data", encode_origin=False)
    score_rows, pfi_rows, loco_rows, masking_rows = [], [], [], []
    for seed in range(SPLITS):
        scores, pfi, loco, masking = evaluate_split(data.X, data.y, seed)
        score_rows.extend(scores)
        pfi_rows.extend(pfi)
        loco_rows.extend(loco)
        masking_rows.extend(masking)
        print(f"Completed split {seed + 1}/{SPLITS}", flush=True)

    scores = pd.DataFrame(score_rows)
    pfi = pd.DataFrame(pfi_rows)
    loco = pd.DataFrame(loco_rows)
    masking = pd.DataFrame(masking_rows)
    individual = pfi.loc[pfi["feature"].isin(FEATURES)]
    pfi["rank"] = individual.groupby(["split", "model"])["delta_mae"].rank(ascending=False)
    pairs = compare_rankings(scores, pfi)
    summary = scores.groupby("model", sort=False).agg(
        validation_mae_mean=("validation_mae", "mean"),
        test_mae_mean=("test_mae", "mean"),
        test_mae_sd=("test_mae", "std"),
        selected_splits=("selected_on_validation", "sum"),
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    summary.to_csv(OUTPUT / "score_summary.csv")
    pairs.to_csv(OUTPUT / "model_pairs.csv", index=False)
    tolerance_summary(scores, pairs).to_csv(OUTPUT / "sensitivity.csv", index=False)
    pfi.to_csv(OUTPUT / "pfi.csv", index=False)
    loco.to_csv(OUTPUT / "loco.csv", index=False)
    masking.to_csv(OUTPUT / "masking.csv", index=False)
    shared = pairs.loc[pairs["selected_on_validation"]]
    plot_performance(scores, MAE_TOLERANCE, OUTPUT / "performance.png")
    plot_paired_pfi(shared, pfi, OUTPUT / "paired_pfi.png")
    plot_rankings(shared, MAE_TOLERANCE, OUTPUT / "rankings.png")
    plot_importance(pfi.loc[pfi["selected_on_validation"]], "Permutation feature importance", OUTPUT / "pfi.png")
    plot_importance(loco.loc[loco["selected_on_validation"]], "Leave one covariate out", OUTPUT / "loco.png")
    plot_masking(masking.loc[masking["selected_on_validation"]], OUTPUT / "masking.png")
    print(summary.round(3).to_string())
    print(f"Saved results to {OUTPUT}")


if __name__ == "__main__":
    main()
