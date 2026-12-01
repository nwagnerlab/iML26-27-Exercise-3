from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from iml_feature_effects.data import Dataset, load_appliances_energy, load_auto_mpg, load_dry_bean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 0


def train_and_score(
    dataset: Dataset,
    model: BaseEstimator,
    score: Callable[[pd.Series, np.ndarray], float],
    *,
    test_size: float = 0.25,
    shuffle: bool = True,
    stratify: pd.Series | None = None,
) -> None:
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X, dataset.y, test_size=test_size, random_state=SEED, shuffle=shuffle, stratify=stratify
    )
    model.fit(X_train, y_train)
    scores = pd.DataFrame(
        [
            {
                "dataset": dataset.name,
                "metric": score.__name__,
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "train_score": score(y_train, model.predict(X_train)),
                "test_score": score(y_test, model.predict(X_test)),
            }
        ]
    )
    output = RESULTS / dataset.name
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "scores.csv", index=False)
    print(scores.to_string(index=False))


def main() -> None:
    auto = load_auto_mpg(DATA)
    forest = make_pipeline(
        SimpleImputer(strategy="median"), RandomForestRegressor(min_samples_leaf=3, random_state=SEED)
    )
    train_and_score(auto, forest, mean_absolute_error)

    energy = load_appliances_energy(DATA)
    tree = DecisionTreeRegressor(random_state=SEED)
    train_and_score(energy, tree, mean_absolute_error, test_size=0.3, shuffle=False)

    beans = load_dry_bean(DATA)
    logistic = make_pipeline(StandardScaler(), LogisticRegression())
    train_and_score(beans, logistic, accuracy_score, stratify=beans.y)


if __name__ == "__main__":
    main()
