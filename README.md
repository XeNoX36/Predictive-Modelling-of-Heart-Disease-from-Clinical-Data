# Predictive Modelling of Heart Disease from Clinical Data: a Leakage-Safe Machine Learning Pipeline

> Predicting heart-disease status from 13 routine clinical measurements, with an honest evaluation on a small, duplicate-ridden dataset.

![Python](https://img.shields.io/badge/Python-3.13-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange) ![Status](https://img.shields.io/badge/status-complete-brightgreen) ![Cross--validated accuracy](https://img.shields.io/badge/CV%20accuracy-~85%25-success)

---

## Table of contents
1. [Project summary](#project-summary)
2. [The key finding: 70.5% of the data was duplicated](#the-key-finding-705-of-the-data-was-duplicated)
3. [Results](#results)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [Exploratory findings](#exploratory-findings)
7. [Model comparison](#model-comparison)
8. [Final model evaluation](#final-model-evaluation)
9. [What drives the predictions](#what-drives-the-predictions)
10. [Limitations](#limitations)
11. [Repository structure](#repository-structure)
12. [How to run](#how-to-run)
13. [Using the saved model](#using-the-saved-model)
14. [Skills demonstrated](#skills-demonstrated)

---

## Project summary

This project started as an exploratory analysis of the well-known heart-disease dataset. I rebuilt it into a complete **prediction project**: it audits the data, fixes the problems found, benchmarks nine algorithms, tunes and ensembles the best ones, and reports performance in a way that does not overstate what the model can do.

| Question | Answer |
|---|---|
| Task | Binary classification (`target` = 0 / 1) |
| Patients | 302 unique records (1,025 rows in the raw file) |
| Features | 13 clinical variables + 1 engineered feature |
| Final model | Soft-voting ensemble (logistic regression, SVM, random forest, gradient boosting) |
| Honest accuracy | **about 85%** (repeated and nested cross-validation), 82% on the locked test set |
| ROC-AUC | **about 0.91–0.92** in cross-validation, 0.88 on the test set |

## The key finding: 70.5% of the data was duplicated

The raw file has **1,025 rows, but 723 of them are exact duplicates**. Only 302 patients are unique. This matters a great deal for modelling. With duplicates left in, a random split places identical patients in both the training and test sets, so the model is simply remembering rows it has already seen.

![Leakage experiment](images/01_leakage.png)

| Setup | Random-forest hold-out accuracy |
|---|---|
| Raw file, duplicates kept | **about 100%** (an artefact of leakage) |
| Duplicates removed | **about 81%** |

Any "99–100% accurate" model built on this file without de-duplication is not reliable. Every number in this repository uses de-duplicated data.

## Results

| Stage | Accuracy | ROC-AUC |
|---|---|---|
| Benchmark of 9 algorithms (repeated 5-fold CV, training set) | 82–85% | 0.87–0.92 |
| Tuned models and ensembles (repeated CV, training set) | about 85% | about 0.91–0.92 |
| **Nested CV on all 302 patients** (the most trustworthy estimate) | **84–85%** | 0.90–0.92 |
| Locked test set (61 patients), final model | 82% (95% CI 72–92%) | 0.88 (95% CI 0.79–0.96) |

On the test set, the final model reaches **85% sensitivity for `target = 1`** and **79% specificity for `target = 0`**.

**On expectations:** about 85% is the realistic ceiling for this dataset. Logistic regression, SVM, random forest and boosting all land within one or two points of each other. Reported accuracies above roughly 90% on this data usually come from leakage or tuning on the test set.

## Dataset

The dataset has 13 predictors and a binary outcome. The data comes from the UCI heart-disease collection (Cleveland patients), distributed on Kaggle as `heart.csv`.

| Column | Meaning |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest-pain type (codes 0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG result (codes 0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak-exercise ST segment |
| `ca` | Number of major vessels coloured by fluoroscopy (0–3) |
| `thal` | Thalassaemia test result (codes 1–3) |
| `target` | Outcome to predict (0/1) |

> **A note on the target coding.** In this copy of the data, `target = 1` has the *higher* peak heart rate and the *lower* ST depression, which is the clinically healthier profile. The file's coding may therefore be the reverse of the usual "1 = disease". This does not change the predictive modelling, but it should be confirmed with the data source before the classes are interpreted clinically. For this reason the results report sensitivity and specificity for **both** classes.

## Methodology

### 1. Data audit and cleaning
- Checked types, ranges, missing values and duplicates.
- Removed the 723 duplicate rows **before** any split.
- Found impossible category codes (`ca = 4`, `thal = 0`) and set them to missing. Imputation then happens inside the modelling pipeline, so validation data never influences it.
- Kept numeric codes for modelling instead of overwriting them with text labels.

### 2. Exploratory analysis and statistical tests
Distribution plots by outcome, category-level outcome rates, a Spearman correlation matrix and outlier checks. Every visual finding is backed by a test: Mann-Whitney U (effect size = single-feature AUC) for numeric features and chi-square with Cramér's V for categorical ones.

### 3. Feature engineering and preprocessing
- One engineered feature: `hr_pct = thalach / (220 − age)`, the share of the age-predicted maximum heart rate reached.
- Numeric features: median imputation plus a Yeo-Johnson power transform, to handle skew in `chol` and `oldpeak`.
- Nominal features: one-hot encoding, with rare categories grouped.
- Everything lives in a single scikit-learn `Pipeline`, so each cross-validation fold learns its preprocessing only from its own training data.

### 4. Evaluation design (built for a small dataset)
With only 302 patients, a single train/test split is very noisy, so the evaluation uses several layers:
- A **20% stratified test set** (61 patients), locked away until the end.
- **Repeated 5-fold stratified cross-validation** (15 fits per model) for model comparison.
- **Nested cross-validation** to estimate the performance of the whole tuning procedure without optimism.
- **Bootstrap 95% confidence intervals** on the test-set metrics.

### 5. Modelling
Nine algorithms were benchmarked, including a dummy baseline: logistic regression, SVM (RBF), KNN, Naive Bayes, random forest, extra trees, gradient boosting and histogram gradient boosting. The four strongest families were tuned with grid search, then combined into soft-voting and stacking ensembles.

## Exploratory findings

The strongest single signals are the exercise-test and vessel variables. Cholesterol and fasting blood sugar are weak on their own.

![Share of target = 1 by category](images/03_categorical_rates.png)

| Feature | Effect size | p-value |
|---|---|---|
| `thal` | Cramér's V 0.53 | < 1e-18 |
| `cp` | Cramér's V 0.52 | < 1e-16 |
| `ca` | single-feature AUC 0.75 | < 1e-16 |
| `thalach` | single-feature AUC 0.75 | < 1e-12 |
| `oldpeak` | single-feature AUC 0.74 | < 1e-12 |
| `fbs` | Cramér's V 0.02 | 0.76 (not significant) |

## Model comparison

![Model benchmark](images/05_model_benchmark.png)

All nine algorithms beat the majority-class baseline (54% accuracy) by a wide margin and sit close together at 82–85%. Tuning and ensembling gave small, consistent gains rather than a jump:

![Default versus tuned models](images/06_default_vs_tuned.png)

The soft-voting ensemble was selected using training data only, because it combines a high ROC-AUC with low fold-to-fold variance. An ablation check showed the engineered `hr_pct` feature helped by less than a point.

## Final model evaluation

The selected model was refitted on the training set and scored **once** on the locked test set.

![Test-set evaluation](images/07_test_evaluation.png)

| Metric | Test score |
|---|---|
| Accuracy | 0.820 (95% CI 0.721 – 0.918) |
| ROC-AUC | 0.884 (95% CI 0.790 – 0.958) |
| Precision | 0.824 |
| Recall / sensitivity (`target = 1`) | 0.848 |
| Specificity (`target = 0`) | 0.786 |
| F1 | 0.836 |

The confidence intervals are wide because the test set holds only 61 patients. This is why the cross-validated and nested estimates (about 85%) are the better guide to expected performance.

### Threshold and calibration
Using out-of-fold predictions on training data only, the best balanced decision threshold was **0.52**, almost identical to the default 0.5, so no re-thresholding was needed. The calibration curve shows the predicted probabilities track observed outcomes reasonably well.

![Threshold sweep and calibration](images/08_threshold_calibration.png)

## What drives the predictions

Permutation importance was measured on held-out cross-validation folds, not on training data. The number of coloured vessels (`ca`), `thal` and chest-pain type (`cp`) dominate. `sex`, `thalach`, `slope`, `exang` and `oldpeak` contribute smaller amounts. Cholesterol, resting blood pressure, fasting blood sugar and resting ECG add almost nothing once the others are known.

![Permutation importance](images/09_permutation_importance.png)

The logistic-regression odds ratios show the direction of each effect:

![Odds ratios](images/10_odds_ratios.png)

These are **associations, not causal effects**.

## Limitations

- **Small sample:** only 302 unique patients from one source, so confidence intervals are wide.
- **No external validation:** the model has not been tested on an independent cohort.
- **Target coding:** the outcome coding appears reversed relative to convention (see the dataset note above) and should be confirmed.
- **Not a medical device:** this is an educational and portfolio project and must not be used for diagnosis or clinical decisions.

**Possible next steps:** validate on the Hungarian, Swiss or Long Beach VA cohorts from the same UCI repository, add decision-curve analysis to weigh the cost of missed cases against false alarms, and wrap the saved model in a small Streamlit app.

## Repository structure

```
.
├── Heart_Disease_Prediction.ipynb   # full executed notebook (code, outputs, charts)
├── heart.csv                        # raw dataset
├── heart_disease_model.joblib       # final model (preprocessing + ensemble)
├── images/                          # figures used in this README
└── README.md
```

## How to run

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install numpy pandas scipy scikit-learn matplotlib seaborn joblib jupyter
jupyter notebook Heart_Disease_Prediction.ipynb
```

Run all cells from top to bottom. The nested cross-validation step is the slowest and takes a few minutes on a laptop.

## Using the saved model

The saved file contains the preprocessing and the ensemble together, so a raw patient record can be passed in directly. The notebook defines `add_features`, which the pipeline needs, so define it before loading:

```python
import joblib, pandas as pd

def add_features(X):
    X = X.copy()
    X["hr_pct"] = X["thalach"] / (220 - X["age"])
    return X

model = joblib.load("heart_disease_model.joblib")

patient = pd.DataFrame([{
    "age": 58, "sex": 1, "cp": 0, "trestbps": 140, "chol": 240, "fbs": 0,
    "restecg": 1, "thalach": 120, "exang": 1, "oldpeak": 2.4,
    "slope": 1, "ca": 2, "thal": 3,
}])
print(model.predict_proba(patient)[0, 1])   # probability that target = 1
```

## Skills demonstrated

Data auditing and leakage detection · data cleaning · statistical testing · feature engineering · scikit-learn pipelines and `ColumnTransformer` · model benchmarking · hyperparameter tuning · ensembling and stacking · nested cross-validation · bootstrap confidence intervals · threshold analysis and calibration · model interpretation · honest reporting of limitations.

---

**Author:** Samuel Adelaja · B.Sc. Human Anatomy · Data Analyst / Data Scientist
