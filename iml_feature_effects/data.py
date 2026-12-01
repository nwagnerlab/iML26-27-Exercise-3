"""Dataset loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

# OpenML downloads are cached here, relative to the current working directory.
DATA_HOME = Path("data")
PGA_FEATURES = ["Avg Distance", "Fairway Percentage", "gir", "Average Putts", "Average Scrambling"]


@dataclass(frozen=True)
class Dataset:
    """A tabular dataset.

    :param name: Human-readable dataset name, used in result tables and plots.
    :param X: Numeric feature matrix.
    :param y: Target vector.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series | None = None

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def load_bike_sharing(data_home: str | Path = DATA_HOME) -> Dataset:
    """Load the hourly Bike Sharing Demand dataset from OpenML (data id 42712).

    The target is the number of rented bikes per hour. The download is cached in ``data_home``, so
    network access is only needed on the first call.

    :param data_home: Cache directory for the download, relative paths are resolved against the
        current working directory.
    :return: The preprocessed Bike Sharing dataset.
    :rtype: Dataset
    """
    bunch = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff", data_home=data_home)
    # This OpenML version already excludes ``casual`` and ``registered``, which sum to the target.
    X = pd.get_dummies(bunch.data, drop_first=True, dtype=float)
    y = bunch.target.astype(float).rename("count")
    return Dataset(name="bike_sharing", X=X.astype(float), y=y)


def load_pga_tour(data_home: Path = DATA_HOME) -> Dataset:
    target = "Average Score"
    columns = [*PGA_FEATURES, target, "Player Name"]
    data = pd.read_csv(data_home / "pga_tour.csv", usecols=columns).dropna()
    return Dataset(name="pga_tour", X=data[PGA_FEATURES], y=data[target], groups=data["Player Name"])


def load_wine_quality(data_home: Path = DATA_HOME) -> Dataset:
    data = pd.read_csv(data_home / "wine_quality_red.csv")
    features = data.drop(columns="quality")
    groups = features.groupby(list(features.columns), sort=False).ngroup()
    return Dataset(name="wine_quality_red", X=features, y=data["quality"], groups=groups)


def load_auto_mpg(data_home: Path = DATA_HOME, *, encode_origin: bool = True) -> Dataset:
    """Load MPG data, optionally leaving origin for a training-fitted encoder."""
    data = pd.read_csv(data_home / "auto_mpg.csv", na_values="?")
    features = data.drop(columns=["mpg", "car_name"])
    if encode_origin:
        features = pd.get_dummies(features, columns=["origin"], dtype=float)
    return Dataset(name="auto_mpg", X=features, y=data["mpg"])


def load_appliances_energy(
    data_home: Path = DATA_HOME, *, include_rv2: bool = False, include_timestamps: bool = False
) -> Dataset:
    """Load chronologically sorted observations, optionally retaining timestamps as metadata."""
    data = pd.read_csv(data_home / "appliances_energy.csv", parse_dates=["date"]).sort_values("date")
    excluded = ["Appliances", "date"] if include_rv2 else ["Appliances", "date", "rv2"]
    return Dataset(
        name="appliances_energy", X=data.drop(columns=excluded), y=data["Appliances"],
        groups=data["date"] if include_timestamps else None,
    )


def load_dry_bean(data_home: Path = DATA_HOME, *, all_features: bool = False) -> Dataset:
    """Load bean data, optionally retaining every descriptor and correcting the ratio header."""
    data = pd.read_csv(data_home / "dry_bean.csv")
    if all_features:
        features = data.drop(columns="Class").rename(columns={"AspectRation": "AspectRatio"})
    else:
        features = data[["Area", "MajorAxisLength", "MinorAxisLength", "AspectRation"]]
    return Dataset(name="dry_bean", X=features, y=data["Class"])


def load_airfoil_self_noise(data_home: Path = DATA_HOME) -> Dataset:
    data = pd.read_csv(data_home / "airfoil_self_noise.csv")
    target = "scaled_sound_pressure"
    features = data.drop(columns=target)
    setup = features.drop(columns="frequency")
    groups = setup.groupby(list(setup.columns), sort=False).ngroup()
    return Dataset(name="airfoil_self_noise", X=features, y=data[target], groups=groups)
