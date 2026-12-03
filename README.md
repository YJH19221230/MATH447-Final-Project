# Report

## Combined Parts 2 and 3 · Engineered-feature results

[Open the combined notebook in Colab](https://colab.research.google.com/github/YJH19221230/MATH447-Final-Project/blob/main/report.ipynb). You can also upload the [notebook](report.ipynb) directly to Colab. Choose **Run all**. The notebook downloads the CSV from GitHub when a local copy is missing. If Colab cannot access GitHub, upload the [dataset](Bank%20Customer%20Churn%20Prediction%20Project.csv) through Colab's Files panel and rerun the data cell.

**Research question.** How does training sample size affect the test error and generalization gap of logistic regression for bank churn?

We use one L2-regularized logistic regression algorithm with `C=1` and one fixed set of 2,000 test customers. The Math 447 features retain age, add age squared, and replace the raw product count with groups for 1, 2, and 3+ products. Encoding and scaling are fitted on each training subset. The exploratory churn plots use the training pool.

| Full-pool feature set | Train error | Test error | Test ROC-AUC |
|---|---:|---:|---:|
| Raw features | 18.925% | 19.200% | 0.7748 |
| Math 447 features | 14.525% | **14.000%** | **0.8448** |

The always-stay baseline was 20.35% on the same test set. At 8,000 rows, the Math 447 fit's training logistic loss was **0.36131579** and its L2 penalty was **0.00119115**, giving a regularized ERM objective of **0.36250694**.

### Sample-size results

Across ten stratified trials per size (seeds 42–51) with the Math 447 features, mean test error fell from **19.810% at 50 rows to 14.000% at 8,000**. Mean training error rose from **10.400% to 14.525%**, and the signed gap closed from **+9.410 to −0.525 percentage points**. Most of the improvement came early: the gap was 3.9 points at 100 rows, 1.8 at 250, and within one point of zero from 500 rows on. Starting at 6,000 rows, all remaining mean test errors were within 0.25 points of the full-pool error.

Mean ± one sample standard deviation across the ten fits. Errors and accuracy are percentages; the gap is in percentage points. The ERM objective is the mean penalized logistic loss at the fitted coefficients.

| Training rows | Empirical 0–1 loss `L_S(h)` (%) | Estimated true 0–1 loss `L_D(h)` (%) | Generalization gap (pp) | Test accuracy (%) | Mean ERM objective |
|---:|---:|---:|---:|---:|---:|
| 50 | 10.400 ± 4.300 | 19.810 ± 1.550 | 9.410 ± 3.407 | 80.190 | 0.318165 |
| 100 | 14.300 ± 3.164 | 18.210 ± 1.314 | 3.910 ± 4.105 | 81.790 | 0.337931 |
| 250 | 14.760 ± 1.890 | 16.605 ± 0.658 | 1.845 ± 2.069 | 83.395 | 0.356039 |
| 500 | 15.260 ± 1.395 | 15.555 ± 0.309 | 0.295 ± 1.353 | 84.445 | 0.363484 |
| 1,000 | 14.800 ± 0.560 | 14.940 ± 0.376 | 0.140 ± 0.719 | 85.060 | 0.359867 |
| 2,000 | 14.845 ± 0.446 | 14.360 ± 0.280 | −0.485 ± 0.559 | 85.640 | 0.362800 |
| 4,000 | 14.855 ± 0.222 | 14.260 ± 0.154 | −0.595 ± 0.347 | 85.740 | 0.363280 |
| 6,000 | 14.842 ± 0.174 | 14.145 ± 0.080 | −0.697 ± 0.156 | 85.855 | 0.363905 |
| 8,000 | 14.525 ± 0.000 | 14.000 ± 0.000 | −0.525 ± 0.000 | 86.000 | 0.362507 |

From 2,000 rows on, the mean gap is slightly negative: test error is a little below training error. That reflects which customers are in this fixed test set, not a real effect. At 8,000 rows the bars are zero because every trial uses the same training rows.

![Engineered-feature training and test error by sample size](combined_results/error_vs_sample_size.png)

![Engineered-feature generalization gap by sample size](combined_results/generalization_gap_vs_sample_size.png)

### Side experiment for Part 4: what regularization does

The notebook repeats the same fits with the L2 penalty turned off (`C = ∞`, plain ERM). Gaps are in percentage points; test errors are percentages.

| Training rows | Gap, L2 C = 1 | Gap, no regularization | Test error, L2 C = 1 | Test error, no regularization |
|---:|---:|---:|---:|---:|
| 50 | 9.41 | 15.06 | 19.81 | 23.06 |
| 100 | 3.91 | 7.15 | 18.21 | 19.15 |
| 250 | 1.85 | 1.84 | 16.61 | 16.08 |
| 500 | 0.30 | 0.24 | 15.56 | 14.98 |
| 1,000 | 0.14 | −0.10 | 14.94 | 14.47 |
| 2,000 | −0.49 | −0.61 | 14.36 | 14.15 |
| 4,000 | −0.60 | −0.60 | 14.26 | 14.13 |
| 6,000 | −0.70 | −0.75 | 14.15 | 13.99 |
| 8,000 | −0.53 | −0.56 | 14.00 | 14.00 |

![Generalization gap with and without L2 regularization](combined_results/regularization_comparison.png)

With small samples, regularization cuts the gap (15.06 → 9.41 points at 50 rows) and lowers test error (23.06% → 19.81%). The penalty is divided by `n`, so from about 250 rows on the two versions are essentially the same.

### Files

- [Feature comparison](combined_results/feature_comparison.csv)
- [Sample-size summary](combined_results/sample_size_results.csv) and [all 90 trials](combined_results/sample_size_trials.csv)
- [Regularization comparison](combined_results/regularization_comparison.csv)
- [Fitted coefficients](combined_results/coefficients.csv) and [coefficient chart](combined_results/fig_coefficients.png)
- [Churn distribution](combined_results/fig_churn_distribution.png), [churn by feature](combined_results/fig_churn_by_feature.png), and [test confusion matrix](combined_results/fig_confusion_matrix.png)
- [Presentation script for Part 3](presentation.txt)

## Initial Part 3 experiment · Raw features (superseded)

Before the feature engineering was added, the first version of the experiment used the raw features with the same split, model settings (L2, `C=1`) and seeds, at sizes 250 to 8,000. It is kept for reference only; the results above are the ones we present. The script is [findingERM.py](findingERM.py) and its outputs are in [initial_raw_results/](initial_raw_results/).

With raw features, mean test error only moved from 19.675% at 250 rows to 19.200% at 8,000, barely below the 20.35% baseline, and the gap narrowed from 1.115 to 0.275 percentage points. A linear model on the raw columns cannot capture the hump in churn by age or the jump at 3+ products, which is what motivated the Math 447 features.
