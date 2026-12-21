# iML 26/27 – Exercise 3: Limitations of Feature Importance and Feature Effects

## Task 1 – Limitations of different explanation methods

We used three real-world datasets to show limitations of different interpretability methods.

### Auto MPG – Permutation Feature Importance (PFI)

We trained a Random Forest to predict fuel efficiency. Shuffling the number of cylinders increases the prediction error. However, when we remove the feature completely and retrain the model, the prediction error stays almost the same.

This shows that a feature can be important to a trained model while being replaceable by other features during retraining.

### Dry Bean – Conditional Feature Importance (CFI)

The dataset contains a feature called AspectRatio, which can be calculated from two other features. Its conditional feature importance is therefore zero, even though the model uses it for predictions.

This shows that a CFI of zero does not necessarily mean that the model ignores a feature.

### NASA Airfoil – Partial Dependence Plots (PDP)

We investigated the effect of frequency on predicted sound pressure. In some frequency ranges, the PDP shows almost no change. Looking at the individual ICE curves reveals that positive and negative effects partly cancel each other out.

This shows that averaging individual effects can hide important differences between observations.

## Task 2 – Similar performance, different feature importance

We extended our Auto MPG experiment to investigate whether different models can achieve similar predictive performance while relying on different features.

We trained four models across ten different data splits.

- Random Forest
- Gradient Boosting
- Ridge Regression
- TabPFN

For each split, we constructed an empirical Rashomon set containing all models whose validation MAE was within 0.30 mpg of the best model.

We then compared their PFI rankings on the test data. In all three splits where Random Forest and Gradient Boosting qualified together, their test MAE differed by less than 0.10 mpg. However, Random Forest consistently ranked displacement highest, while Gradient Boosting ranked weight highest.

We also investigated whether the models could compensate for missing features using Leave-One-Covariate-Out (LOCO) and how they handled partially missing feature values at prediction time.

Our results show that similar predictive performance can lead to different feature importance rankings. This makes it difficult to draw general conclusions about feature importance based on a single model.

## Reproducibility

All datasets are included in the repository.

To install the dependencies, run:

    uv sync --extra notebook

The complete analysis and visualizations can be found in
`notebooks/exercise_3_feature_importance.ipynb`.

To reproduce Task 2 separately, run:

    uv run python scripts/run_auto_mpg_importance.py

The results are saved in `results/auto_mpg/importance/`.

TabPFN downloads its pretrained model weights on the first run.

## AI statement

We used Codex to help us implement the model training and explanation methods, and create the visualizations. We also used it to discuss / challenge the interpretation of our results.
