"""Initial Part 3 run with RAW features (kept for reference; final results are in report.ipynb)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "initial_raw_results"  # raw-feature run kept for reference
SEED = 42
N_TRIALS = 10
REQUESTED_SIZES = (250, 500, 1000, 2000, 4000, 6000, 8000)
CATEGORICAL = ["country", "gender"]
PLATEAU_TOLERANCE = 0.0025  # 0.25 percentage points


def run_experiment():
    data = pd.read_csv(PROJECT_DIR / "Bank Customer Churn Prediction Project.csv")
    y = data["churn"]
    X = data.drop(columns=["customer_id", "churn"])
    numerical = X.columns.difference(CATEGORICAL, sort=False).tolist()

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    sizes = sorted({min(size, len(X_pool)) for size in REQUESTED_SIZES})
    print(f"Fixed split: {len(X_pool):,} training-pool rows, {len(X_test):,} test rows.")
    print(f"Churn rates: pool {y_pool.mean():.2%}, test {y_test.mean():.2%}.")

    trials = []
    for size in sizes:
        # Explicit, distinct seeds for all trials, with equal sampling budgets.
        for seed in range(SEED, SEED + N_TRIALS):
            if size == len(X_pool):
                # There is only one possible full-pool subset.
                X_train, y_train = X_pool, y_pool
            else:
                X_train, _, y_train, _ = train_test_split(
                    X_pool, y_pool, train_size=size, random_state=seed, stratify=y_pool
                )

            # Fit all preprocessing inside the pipeline on this subset only.
            preprocessing = ColumnTransformer(
                [
                    ("numerical", StandardScaler(), numerical),
                    ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ]
            )
            model = make_pipeline(
                preprocessing, LogisticRegression(max_iter=2000, random_state=SEED)
            )
            model.fit(X_train, y_train)
            train_accuracy = model.score(X_train, y_train)
            test_accuracy = model.score(X_test, y_test)
            train_error = 1 - train_accuracy
            test_error = 1 - test_accuracy
            trials.append(
                {
                    "training_size": size,
                    "train_accuracy": train_accuracy,
                    "test_accuracy": test_accuracy,
                    "train_error": train_error,
                    "test_error": test_error,
                    "generalization_gap": test_error - train_error,
                }
            )

    # Pandas std uses the sample standard deviation (ddof=1).
    return pd.DataFrame(trials).groupby("training_size", as_index=False).agg(
        mean_train_error=("train_error", "mean"),
        std_train_error=("train_error", "std"),
        mean_test_error=("test_error", "mean"),
        std_test_error=("test_error", "std"),
        mean_generalization_gap=("generalization_gap", "mean"),
        std_generalization_gap=("generalization_gap", "std"),
        mean_test_accuracy=("test_accuracy", "mean"),
        std_test_accuracy=("test_accuracy", "std"),
    )


def make_plot(sample_sizes, x_pos, title, ylabel):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{int(size):,}" for size in sample_sizes])
    ax.minorticks_off()
    ax.set(xlabel="Training sample size", ylabel=ylabel, title=title)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    return fig, ax


def save_plots(results):
    sample_sizes = results["training_size"].tolist()
    x_pos = np.arange(len(sample_sizes))
    fig, ax = make_plot(
        sample_sizes, x_pos, "Training and Testing Error vs Training Sample Size", "Error rate"
    )
    for metric, label in [("train_error", "Training error"), ("test_error", "Test error")]:
        ax.errorbar(
            x_pos, results[f"mean_{metric}"],
            yerr=results[f"std_{metric}"], fmt="o-", capsize=4, label=label,
        )
    ax.legend(title="Mean ± 1 trial SD")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "error_vs_sample_size.png", dpi=220)
    plt.close(fig)

    fig, ax = make_plot(
        sample_sizes, x_pos, "Generalization Gap vs Training Sample Size",
        "Test error − training error",
    )
    ax.axhline(0, linestyle="--", linewidth=1, alpha=0.5)
    ax.errorbar(
        x_pos, results["mean_generalization_gap"],
        yerr=results["std_generalization_gap"], fmt="o-", capsize=4,
        label="Mean ± 1 trial SD",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "generalization_gap_vs_sample_size.png", dpi=220)
    plt.close(fig)


def describe_change(start, end):
    difference = end - start
    if abs(difference) < 0.00005:
        return "remained stable"
    direction = "rose" if difference > 0 else "fell"
    return f"{direction} by {abs(difference) * 100:.2f} percentage points"


def print_interpretation(results):
    first, last = results.iloc[0], results.iloc[-1]
    print(f"\nFrom {first.training_size:,.0f} to {last.training_size:,.0f} training rows:")
    for metric, label in [
        ("mean_train_error", "Mean training error"),
        ("mean_test_error", "Mean test error"),
        ("mean_generalization_gap", "Mean signed generalization gap"),
    ]:
        start, end = first[metric], last[metric]
        endpoints = f"{start:.3%} to {end:.3%}"
        if metric == "mean_generalization_gap":
            endpoints = f"{start * 100:.3f} to {end * 100:.3f} percentage points"
        print(f"- {label} {describe_change(start, end)} ({endpoints}).")
    print(f"- Full-pool test accuracy was {last.mean_test_accuracy:.2%}.")

    test_errors = results["mean_test_error"].to_numpy()
    best_index = test_errors.argmin()
    best_size = results["training_size"].iloc[best_index]
    print(f"- The lowest mean test error was {test_errors[best_index]:.3%} at {best_size:,} rows.")
    distances = np.abs(test_errors - test_errors[-1])
    remaining_max = np.maximum.accumulate(distances[::-1])[::-1]
    plateau_index = np.flatnonzero(remaining_max <= PLATEAU_TOLERANCE)[0]
    if plateau_index < len(results) - 1:
        size = results["training_size"].iloc[plateau_index]
        print(
            f"- Diminishing returns began around {size:,} rows by a descriptive rule: "
            f"all means from there onward were within {100 * PLATEAU_TOLERANCE:.2f} "
            "percentage points of the full-pool test error."
        )
    else:
        print("- The tested sizes did not show an earlier plateau by the 0.25-point rule.")

    gaps = results["mean_generalization_gap"].to_numpy()
    if np.any(np.diff(gaps) > 0):
        print("- The signed gap sometimes rose between sizes. Random subset composition "
              "can explain small fluctuations, and theory does not require monotonicity.")
    if last.mean_test_error < first.mean_test_error and abs(gaps[-1]) < abs(gaps[0]):
        print("- The endpoint comparison supports the expected pattern: lower test error "
              "and a smaller absolute gap with more training data.")
    else:
        print("- Compare both endpoint test error and absolute gap: these results do not "
              "show both decreasing together, so support for the expected pattern is mixed.")
    print("- Bars summarize variability across subsets on this fixed test set. The full-pool "
          "fits reuse identical training rows, so their trial SD is zero.")

    print(
        "\nMATH 447 connection: Logistic regression uses regularized empirical risk "
        "minimization with logistic loss. We report 0–1 classification error: training "
        "error is L_S(h), and fixed test error estimates the population risk L_D(h). "
        "Their signed difference estimates L_D(h) − L_S(h). Larger representative "
        "samples generally reduce overfitting and uncertainty about generalization."
    )


def main():
    results = run_experiment()
    print("\nTrial means and sample standard deviations (rates):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    results.to_csv(OUTPUT_DIR / "sample_size_results.csv", index=False)
    save_plots(results)
    print_interpretation(results)


if __name__ == "__main__":
    main()
