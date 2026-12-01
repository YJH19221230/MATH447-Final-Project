# Report

## Combined Parts 2 and 3 · Engineered-feature results

[Open the combined notebook in Colab](https://colab.research.google.com/github/YJH19221230/MATH447-Final-Project/blob/main/report.ipynb) once it is on GitHub. You can also upload the [notebook](report.ipynb) directly to Colab. Choose **Run all**. The notebook downloads the CSV from GitHub when a local copy is missing. If Colab cannot access GitHub, upload the [dataset](Bank%20Customer%20Churn%20Prediction%20Project.csv) through Colab's Files panel and rerun the data cell.

We use one L2-regularized logistic regression algorithm with `C=1` and one fixed set of 2,000 test customers. The Math 447 features retain age, add age squared, and replace the raw product count with groups for 1, 2, and 3+ products. Encoding and scaling are fitted on each training subset. The exploratory churn plots use the training pool.

| Full-pool feature set | Train error | Test error | Test ROC-AUC |
|---|---:|---:|---:|
| Raw features | 18.925% | 19.200% | 0.7748 |
| DSO 510 features | 17.988% | 17.300% | 0.7915 |
| Math 447 features | 14.525% | **14.000%** | **0.8448** |

The always-stay baseline was 20.35% on the same test set. At 8,000 rows, the Math 447 fit's training logistic loss was **0.36131579** and its L2 penalty was **0.00119115**, giving a regularized ERM objective of **0.36250694**.

Across ten stratified trials per size with the Math 447 features, mean test error decreased from **16.605% at 250 rows to 14.000% at 8,000**. Mean training error changed from **14.760% to 14.525%**, and the signed gap moved from **+1.845 to −0.525 percentage points**. At full size, test error was 0.525 points below training error on this split. Starting at 6,000 rows, all remaining mean test errors were within 0.25 points of the full-pool error.

![Engineered-feature training and test error by sample size](combined_results/error_vs_sample_size.png)

![Engineered-feature generalization gap by sample size](combined_results/generalization_gap_vs_sample_size.png)

- [Feature comparison](combined_results/feature_comparison.csv)
- [Sample-size summary](combined_results/sample_size_results.csv) and [all 70 trials](combined_results/sample_size_trials.csv)
- [Fitted coefficients](combined_results/coefficients.csv) and [coefficient chart](combined_results/fig_coefficients.png)
- [Churn distribution](combined_results/fig_churn_distribution.png), [churn by feature](combined_results/fig_churn_by_feature.png), and [test confusion matrix](combined_results/fig_confusion_matrix.png)

## Initial Part 3 experiment · Raw features

The report below records the original experiment and its companion Python script and presentation notes. The combined notebook above contains the updated feature engineering and training-size results.

**Research question**  
How does training sample size affect bank churn prediction and the generalization gap of logistic regression?

From 250 to 8,000 training customers, mean test error fell from **19.675% to 19.200%** and the mean generalization gap narrowed from **1.115 to 0.275 percentage points**. Mean training error rose slightly from **18.560% to 18.925%**.

## Experiment design

- **Dataset.** 10,000 bank customers. The target was `churn`, with 1 for customers who left and 0 for customers who stayed. The ten predictors were credit score, country, gender, age, tenure, balance, number of products, credit card status, active membership, and estimated salary. Customer ID was dropped.
- **Fixed split.** One stratified 80/20 split with seed 42 created an 8,000-row training pool and a 2,000-row test set. The churn rates were 20.38% and 20.35%, respectively. Reusing the same test customers held the evaluation sample constant across fits.
- **Model.** The experiment used one model type, logistic regression with scikit-learn's default L2 regularization (`C=1`), `max_iter=2000`, and `random_state=42`. There were 70 fits across seven training sizes, using ten stratified trials per size with seeds 42 through 51. At 8,000 rows, each fit used the entire pool.
- **Preprocessing.** Each pipeline fit its own `StandardScaler` for numerical predictors and `OneHotEncoder(handle_unknown="ignore")` for country and gender using only that trial's training rows. The fitted transformations were applied to the held-out customers.

## Results by training size

The classification metrics are mean ± one sample standard deviation across the ten fits. Error and accuracy are percentages. Both entries in the gap column are in percentage points. The ERM objective is the mean penalized logistic loss at the fitted coefficients.

| Training rows | Empirical 0–1 loss `L_S(h)` (%) | Estimated true 0–1 loss `L_D(h)` (%) | Generalization gap (pp) | Test accuracy (%) | Mean ERM objective |
|---:|---:|---:|---:|---:|---:|
| 250 | 18.560 ± 0.602 | 19.675 ± 0.348 | 1.115 ± 0.541 | 80.325 ± 0.348 | 0.412440 |
| 500 | 18.700 ± 1.205 | 19.350 ± 0.411 | 0.650 ± 1.352 | 80.650 ± 0.411 | 0.423601 |
| 1,000 | 18.660 ± 0.497 | 19.285 ± 0.270 | 0.625 ± 0.440 | 80.715 ± 0.270 | 0.424601 |
| 2,000 | 18.600 ± 0.292 | 19.260 ± 0.257 | 0.660 ± 0.370 | 80.740 ± 0.257 | 0.426283 |
| 4,000 | 18.850 ± 0.250 | 19.160 ± 0.277 | 0.310 ± 0.434 | 80.840 ± 0.277 | 0.429528 |
| 6,000 | 18.913 ± 0.135 | 19.155 ± 0.136 | 0.242 ± 0.189 | 80.845 ± 0.136 | 0.429781 |
| 8,000 | 18.925 ± 0.000 | 19.200 ± 0.000 | 0.275 ± 0.000 | 80.800 ± 0.000 | 0.429292 |

![Mean training and testing error by sample size, with one standard deviation error bars](error_vs_sample_size.png)

Training error stayed near 19% and rose slightly overall. Test error improved by 0.475 percentage points from 250 to 8,000 rows. The lowest observed mean test error was 19.155% at 6,000 rows, only 0.045 percentage points below the full-pool result. By a descriptive rule, diminishing returns began around 500 rows. From that point onward, every mean test error was within 0.25 percentage points of the full-pool result.

![Mean generalization gap by sample size, with one standard deviation error bars](generalization_gap_vs_sample_size.png)

The signed gap narrowed by 0.840 percentage points overall, with small increases from 1,000 to 2,000 and from 6,000 to 8,000 rows. Variation in training-subset composition can account for small fluctuations. The error bars measure training-subset variability conditional on the fixed test set. At 8,000 rows the bars are zero because each trial used the same training rows.

## How the ERM solution was found

For each trial, `LogisticRegression.fit()` used scikit-learn's default L-BFGS solver to fit weights `w` and an intercept `b`. For `n` training examples, transformed predictors `x_i`, binary labels `y_i`, and scores `z_i`, the objective in mean-loss form was

```text
z_i = dot(w, x_i) + b

ERM objective = (1/n) × Σ [log(1 + exp(z_i)) − y_i × z_i]
                + sum of squared weights / (2 × n × C)

The sum Σ runs from i = 1 to n. Here C = 1.
```

The intercept is excluded from the penalty. Evaluating the objective at the full-pool fitted coefficients gave **0.42916637** in mean training logistic loss plus **0.00012548** in L2 penalty, for a total of **0.42929185**.

Under 0–1 loss, `L_S(h)` is the fraction of mistakes on the training subset. At 8,000 rows, that was **1,514 / 8,000 = 18.925%**. The true risk `L_D(h)` is the probability of a mistake on a customer drawn from the underlying distribution. The fixed test set estimates it at **384 / 2,000 = 19.200%**, giving an estimated signed gap of **0.275 percentage points**.

The endpoint comparison is consistent with generalization theory on this dataset and split. A larger representative sample can better capture variation in the population, reducing overfitting and uncertainty about performance on unseen customers.

## Fitted coefficients at 8,000 rows

| Predictor after preprocessing | Coefficient |
|---|---:|
| Credit score | −0.086010 |
| **Age** | **+0.739223** |
| Tenure | −0.020150 |
| Balance | +0.160909 |
| Number of products | −0.070181 |
| Has credit card | −0.032123 |
| Active member | −0.515791 |
| Estimated salary | +0.047776 |
| Country: France | −0.569897 |
| Country: Germany | +0.253484 |
| Country: Spain | −0.523565 |
| Gender: Female | −0.157927 |
| Gender: Male | −0.682052 |
| Intercept | −0.848878 |

Age had the largest absolute coefficient among the transformed predictors. With the other predictors held fixed, a one-standard-deviation increase in age multiplies the model's predicted odds of churn by `exp(0.739223) ≈ 2.09`. The coefficient magnitudes depend on how predictors were scaled and encoded. A comparison between two categories uses the difference between their coefficients because changing category switches two indicator values.

## Project files

- [Finding ERM script](findingERM.py)
- [Full classification results CSV](sample_size_results.csv)
- [Presentation script](presentation.txt)
