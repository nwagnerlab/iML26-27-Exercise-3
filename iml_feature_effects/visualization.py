from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_effects(curves: pd.DataFrame, path: Path) -> None:
    features = curves.groupby("feature", sort=False)
    columns = min(3, len(features))
    rows = (len(features) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows), squeeze=False, layout="constrained")
    for ax, (feature, feature_curves) in zip(axes.flat, features, strict=False):
        for alpha, alpha_curves in feature_curves.groupby("alpha", sort=False):
            summary = alpha_curves.groupby("value")["effect"].agg(["mean", "std"])
            mean, std = summary["mean"], summary["std"]
            (line,) = ax.plot(summary.index, mean, label=f"alpha = {alpha:g}")
            ax.fill_between(summary.index, mean - std, mean + std, color=line.get_color(), alpha=0.12)
        ax.set(xlabel=feature, ylabel="Centered partial dependence")
    for ax in axes.flat[len(features) :]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Mean ± 1 SD", loc="outside lower center", ncols=len(labels))
    fig.savefig(path, dpi=150)
    plt.close(fig)


MODEL_COLORS = {
    "Random Forest": "#23619A",
    "Gradient Boosting": "#C55526",
    "Ridge": "#79508C",
    "TabPFN": "#138071",
}


def save_study_figure(fig, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_performance(scores: pd.DataFrame, tolerance: float, path: Path) -> None:
    fig, (validation, test) = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    labels = []
    for i, (name, rows) in enumerate(scores.groupby("model", sort=False)):
        member = rows["selected_on_validation"]
        labels.append(f"{name}   {member.sum()}/{len(rows)}")
        y = i + np.linspace(-0.24, 0.24, len(rows))
        for ax, metric in [(validation, "validation_gap"), (test, "test_mae")]:
            color = MODEL_COLORS[name]
            ax.scatter(rows[metric], y, facecolors=np.where(member, color, "white"), edgecolors=color, s=35)
            ax.grid(axis="x", alpha=0.2)
    validation.set_yticks(range(len(labels)), labels)
    validation.invert_yaxis()
    validation.axvline(tolerance, color="0.35", linestyle="--", linewidth=1)
    validation.set(title=f"Validation · ε = {tolerance:.2f} mpg", xlabel="MAE above split winner (mpg)")
    test.set(title="Held-out performance", xlabel="Test MAE (mpg)")
    fig.suptitle("Rashomon set membership by split", fontweight="bold")
    fig.supxlabel("Filled points mark selected models. Counts show membership across splits.", fontsize=10)
    save_study_figure(fig, path)


def plot_paired_pfi(pairs: pd.DataFrame, pfi: pd.DataFrame, path: Path) -> None:
    forest, boosting = "Random Forest", "Gradient Boosting"
    shared = pairs.loc[(pairs["model_1"] == forest) & (pairs["model_2"] == boosting)]
    individual = pfi.loc[pfi["rank"].notna()]
    features = individual["feature"].unique()
    positions = np.arange(len(features)) + 1.5
    fig, axes = plt.subplots(
        1,
        max(1, len(shared)),
        figsize=(max(10, len(shared) * 3.5), 4.6),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    first = axes[0, 0]
    if shared.empty:
        first.set_axis_off()
        first.text(0.5, 0.5, "No shared validation splits", ha="center")
    for ax, pair in zip(axes.flat, shared.itertuples(), strict=False):
        ax.set_title(f"Split {pair.split} · gap {pair.test_mae_gap:.3f} mpg", fontsize=11)
        ax.axhline(0.75, color="0.8", linewidth=1)
        for name, mae, offset in [(forest, pair.test_mae_1, -0.18), (boosting, pair.test_mae_2, 0.18)]:
            rows = individual.loc[(individual["split"] == pair.split) & (individual["model"] == name)]
            bar = ax.barh(offset, mae, height=0.32, color=MODEL_COLORS[name], label=name)
            ax.bar_label(bar, fmt="%.2f", padding=3, fontsize=9)
            ax.barh(positions + offset, rows["delta_mae"], height=0.32, xerr=rows["mc_se"], color=MODEL_COLORS[name])
        ax.set_yticks(np.r_[0, positions], ["Test MAE", *(feature.capitalize() for feature in features)])
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.margins(x=0.20)
    if not shared.empty:
        first.invert_yaxis()
        fig.legend(*first.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.suptitle("Test error and feature reliance on jointly selected splits", fontweight="bold")
    first.set_ylabel("Test error (mpg) and PFI (ΔMAE in mpg)")
    save_study_figure(fig, path)


def plot_importance(scores: pd.DataFrame, title: str, path: Path) -> None:
    models = scores.groupby("model", sort=False)
    features = scores["feature"].unique()
    positions = np.arange(len(features))
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for offset, (name, rows) in zip(np.linspace(-0.28, 0.28, len(models)), models, strict=True):
        summary = rows.groupby("feature")["delta_mae"].agg(["mean", "std"]).reindex(features)
        ax.errorbar(
            summary["mean"],
            positions + offset,
            xerr=summary["std"].fillna(0),
            fmt="o",
            capsize=3,
            color=MODEL_COLORS[name],
            label=f"{name} (n={rows['split'].nunique()})",
        )
    ax.axvline(0, color="0.45", linewidth=1)
    ax.set_yticks(positions, [feature.replace("_", " ").capitalize() for feature in features])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.set(xlabel="Change in test MAE (mpg)", title="Mean ± 1 SD over selected splits per model")
    fig.suptitle(title, fontweight="bold")
    fig.legend(loc="outside lower center", ncols=2)
    save_study_figure(fig, path)


def plot_rankings(pairs: pd.DataFrame, tolerance: float, path: Path) -> None:
    fig, (gap, correlation) = plt.subplots(1, 2, sharey=True, figsize=(11, 4.8), layout="constrained")
    labels = []
    for i, ((first, second), rows) in enumerate(pairs.groupby(["model_1", "model_2"], sort=False)):
        labels.append(f"{first} / {second}")
        y = i + np.linspace(-0.27, 0.27, len(rows))
        for different, color, marker, label in [
            (False, "#23619A", "o", "Same top feature"),
            (True, "#C55526", "D", "Different top features"),
        ]:
            mask = rows["different_top"] == different
            gap.scatter(
                rows.loc[mask, "test_mae_gap"], y[mask], color=color, marker=marker, label=label if i == 0 else None
            )
            correlation.scatter(rows.loc[mask, "spearman"], y[mask], color=color, marker=marker)
    gap.set_yticks(range(len(labels)), labels)
    gap.invert_yaxis()
    gap.axvline(tolerance, color="0.4", linestyle="--", linewidth=1)
    gap.set(xlabel="Absolute test MAE gap (mpg)", title="Prediction error")
    correlation.set(xlabel="Spearman ρ over four features", title="PFI rank agreement", xlim=(-1.08, 1.08))
    for ax in (gap, correlation):
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Model pairs in the same Rashomon set · one point per shared split", fontweight="bold")
    fig.legend(loc="outside lower center", ncols=2)
    save_study_figure(fig, path)


def plot_masking(scores: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.8), layout="constrained", sharey=True)
    for ax, (feature, rows) in zip(axes, scores.groupby("feature", sort=False), strict=True):
        for name, model_rows in rows.groupby("model", sort=False):
            means = model_rows.groupby("percent")["delta_mae"].mean()
            label = f"{name} (n={model_rows['split'].nunique()})"
            ax.plot(means.index, means, "o-", ms=4, color=MODEL_COLORS[name], label=label)
        ax.set(title=feature.replace("_", " ").capitalize(), xticks=[0, 50, 100])
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Change in test MAE (mpg)")
    fig.suptitle("Missing values at prediction time", fontweight="bold")
    axes[2].set_xlabel("Share of complete test vehicles masked (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save_study_figure(fig, path)
