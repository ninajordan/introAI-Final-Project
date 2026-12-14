"""
CS5100 Final Project - Phase 2
Elements for reconstruting from the git commit provided
Nina Jordan

Reproduces experimental results for feature selection,
stacking, class balancing, and online learning.
"""

from pathlib import Path

from student_project import (
    load_data,
    evaluate_feature_selection,
    evaluate_stacking,
    evaluate_online_learning
)


def main():

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    df = load_data()

    print("\nDataset dimensions:", df.shape)

    if df.shape != (395, 33):
        raise ValueError("Full student mathematics dataset required.")

    # Experiment 1: Baseline and Feature Selection

    print("\nEXPERIMENT 1: FEATURE SELECTION")

    features = evaluate_feature_selection()

    print(features.round(4).to_string(index=False))

    features.to_csv(
        results_dir / "feature_selection_results.csv",
        index=False
    )

    # Experiment 2: Original Stacking

    print("\nEXPERIMENT 2: ORIGINAL STACKING")

    stacking = evaluate_stacking(balanced=False)

    print(stacking.round(4).to_string(index=False))

    stacking.to_csv(
        results_dir / "stacking_results.csv",
        index=False
    )

    # Experiment 3: Balanced Stacking

    print("\nEXPERIMENT 3: BALANCED STACKING")

    balanced = evaluate_stacking(balanced=True)

    print(balanced.round(4).to_string(index=False))

    balanced.to_csv(
        results_dir / "balanced_stacking_results.csv",
        index=False
    )

    # Experiments 4 and 5: Online Learning

    metrics = ["Accuracy", "Precision", "Recall", "F1"]

    for rate in ["constant", "invscaling"]:

        print("\nONLINE LEARNING:", rate)

        online = evaluate_online_learning(
            k=15,
            learning_rate=rate
        )

        online.to_csv(
            results_dir / f"online_learning_{rate}.csv",
            index=False
        )

        summary = online.groupby(
            ["Stage", "Model"]
        )[metrics].mean()

        print(summary.round(4).to_string())

        summary.to_csv(
            results_dir / f"online_summary_{rate}.csv"
        )

        # Compare incoming batches after initial update

        batches = online[
            online["Stage"].isin(
                ["Batch 2", "Batch 3", "Batch 4"]
            )
        ]

        comparisons = []

        for metric in metrics:

            comparison = batches.pivot(
                index=["Seed", "Stage"],
                columns="Model",
                values=metric
            )

            difference = (
                comparison["Online"] - comparison["Static"]
            ).round(10)

            comparisons.append({
                "Metric": metric,
                "Improved": (difference > 0).sum(),
                "Unchanged": (difference == 0).sum(),
                "Declined": (difference < 0).sum(),
                "Average change": difference.mean()
            })

        import pandas as pd

        comparison_results = pd.DataFrame(comparisons)

        print("\nIncoming batch comparisons:")
        print(comparison_results.round(4).to_string(index=False))

        comparison_results.to_csv(
            results_dir / f"online_comparison_{rate}.csv",
            index=False
        )

    print("\nAll experiments completed successfully.")
    print("Results saved to:", results_dir)


if __name__ == "__main__":
    main()
