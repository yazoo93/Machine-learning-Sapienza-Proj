
import json
from pathlib import Path
from plots import plot_boundaries, plot_curves
from experiments import CURVE_DATASET, DATASETS, evaluate_dataset, fit_dataset


def main():
    root = Path(__file__).resolve().parent
    output = root / "results"
    output.mkdir(exist_ok=True)
    data = root / "data"

    fits = {}
    datasets = {}

    for name in DATASETS:
        fits[name] = fit_dataset(name, data / f"{name}.npz")

    for name, (train_split, checks, candidates, selected, by_width) in fits.items():
        summary, widths = evaluate_dataset(
            data / f"{name}.npz", checks, selected, by_width)

        datasets[name] = {
            "checks": checks,
            "selected": summary,
            "width_comparison": widths,
            "candidates": candidates
        }

        print(name)
        print(summary)
        print(widths)

        plot_boundaries(name, train_split, selected, output)

        if name == CURVE_DATASET:
            plot_curves(selected, output)

    with open(output / "experiments.json", "w", encoding="utf-8") as file:
        json.dump(datasets, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
