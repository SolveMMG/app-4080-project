"""Run every experiment and save the tables to results/ and the plots to figures/."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.download_data import download  # noqa: E402
from src.evaluate import (  # noqa: E402
    plot_confusion_matrices,
    plot_leakage,
    plot_predicted_vs_actual,
    run_experiment,
)
from src.preprocess import DATA_PATH  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=150)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        download()

    results, predictions = {}, {}
    for task in ("classification", "regression"):
        for include_grades in (False, True):
            key = task, include_grades
            name = f"{task}_{'with' if include_grades else 'without'}_grades"
            results[key], predictions[key] = run_experiment(task, include_grades)
            results[key].round(3).to_csv(RESULTS / f"{name}.csv")
            print(f"\n{name}\n{results[key].round(3).to_string()}")

    for include_grades in (False, True):
        label = "with" if include_grades else "without"
        save_figure(
            plot_confusion_matrices(
                predictions["classification", include_grades],
                f"Test set confusion matrices, {label} G1 and G2",
            ),
            f"confusion_matrices_{label}_grades",
        )
    save_figure(
        plot_leakage(results, "classification", "macro_f1", "Test macro F1 (higher is better)"),
        "leakage_classification",
    )
    save_figure(
        plot_leakage(results, "regression", "rmse", "Test RMSE in grade points (lower is better)"),
        "leakage_regression",
    )
    save_figure(plot_predicted_vs_actual(results, predictions), "predicted_vs_actual")
    print(f"\nSaved tables to {RESULTS} and figures to {FIGURES}")


if __name__ == "__main__":
    main()
