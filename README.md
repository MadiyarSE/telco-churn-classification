# Telco Customer Churn: Classifier Comparison

Predicting customer churn for a telecom provider and comparing three classifier
families (linear, instance-based, gradient-boosted trees) with a careful,
reproducible evaluation: 5-fold cross-validation, repeated holdout splits,
hyperparameter sensitivity, preprocessing ablations and runtime analysis.

**Dataset:** [Telco Customer Churn (OpenML 42178)](https://www.openml.org/d/42178),
7,043 customers, 19 features (15 categorical, 4 numeric), target `Churn`
(26.5% positive).

## Key findings

| Model (best setting) | CV ROC-AUC | Holdout ROC-AUC | Holdout F1 | Holdout recall | Fit time |
|---|---|---|---|---|---|
| Logistic Regression (C=1) | 0.846 | 0.842 | 0.604 | 0.559 | 0.06 s |
| Logistic Regression (C=1, balanced) | 0.846 | 0.842 | 0.614 | 0.783 | 0.06 s |
| kNN (k=51) | 0.834 | 0.829 | 0.582 | 0.586 | 0.02 s |
| CatBoost (depth 4, lr 0.01) | 0.851 | 0.846 | 0.575 | 0.511 | 1.7 s |
| CatBoost (depth 4, lr 0.01, balanced) | 0.850 | 0.847 | 0.629 | 0.807 | 1.5 s |

- **Accuracy is misleading here.** An always-"no churn" baseline reaches 73.5%
  accuracy but F1 = 0, so I rely on ROC-AUC, F1, precision/recall and balanced
  accuracy.
- **Simpler beats complex.** Shallow trees and small learning rates won; tuned
  CatBoost is both better and about 2x faster than the defaults.
- **CatBoost > LogReg > kNN, consistently.** In a paired comparison over 10 random
  splits CatBoost beat Logistic Regression in 10/10 splits (+0.0045 ROC-AUC) and
  Logistic Regression beat kNN in 10/10 (+0.0124). The CatBoost gain is small and
  costs more than 20x the training time.
- **Scaling matters for kNN** (up to +0.076 ROC-AUC), only speeds up Logistic
  Regression (~10x faster training), and is irrelevant for CatBoost.
- **`class_weight="balanced"` does not improve ranking** (ROC-AUC unchanged); it
  moves the precision/recall trade-off (LogReg recall 0.56 -> 0.78).
- **A single holdout split is noisy:** the same CatBoost model ranged from 0.833 to
  0.866 ROC-AUC over 10 random splits, more than the gap between models.
- **Hidden missing values:** 11 blank `TotalCharges` entries are brand-new customers
  (`tenure = 0`) and were set to 0 instead of being median-imputed.
- Removing the collinear `TotalCharges`, dropping one dummy column for binary
  features, or using CatBoost's native categorical handling changed ROC-AUC by
  at most 0.001 (native handling was 2.5x slower).

## Methodology

- Stratified 80/20 holdout (seed 42) plus stratified 5-fold CV on the training set;
  all models are evaluated on identical splits.
- All preprocessing (scaling, one-hot encoding) lives inside scikit-learn
  `Pipeline`s, so it is fitted on training data only (no leakage).
- Hyperparameters were varied one at a time: kNN `k` x scaling, LogReg `C` x
  scaling, CatBoost `depth` and `learning_rate`; then the best combination.
- The test set was used only for the final comparison, not for tuning.
- Runtime measured against training-set size (10%-100%).

## Figures

![Churn rate by category](figures/fig_churn_by_category.png)
![kNN: effect of k and scaling](figures/fig_knn_k_scaling.png)
![Holdout variability](figures/fig_holdout_variability.png)
![Runtime vs training size](figures/fig_runtime_vs_size.png)

## Repository structure

```
telco_churn.ipynb        # full analysis (data cleaning -> EDA -> experiments)
requirements.txt         # pinned library versions
figures/                 # all plots used in the analysis
results/final_comparison.csv   # CV vs holdout summary table
```

## Run it

```bash
pip install -r requirements.txt
jupyter notebook telco_churn.ipynb
```

The notebook downloads the data via `fetch_openml` (internet required on the first
run) and uses fixed random seeds. Tested with Python 3.10, scikit-learn 1.6.1,
pandas 2.2.3, CatBoost 1.2.10.