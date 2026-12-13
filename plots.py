import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


REGIONS = ListedColormap(["#dbeafa", "#fbe0c4"])
POINTS = ListedColormap(["#1e59a0", "#aa4b14"])
TITLES = {"logistic": "Logistic", "svm": "Linear SVM", "network": "ReLU network (seed 0)",
          "mapped": "Mapped logistic"}


def save_plot(fig, path):
    fig.savefig(path, dpi=185, bbox_inches="tight")
    plt.close(fig)


def plot_boundaries(name, train_split, selected, output):
    x, y = train_split
    lower, upper = x.min(axis=0), x.max(axis=0)
    margin = 0.07 * (upper - lower)
    xx, yy = np.meshgrid(*(np.linspace(lo, hi, 241) for lo, hi in zip(lower - margin, upper + margin)))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    fig, axes = plt.subplots(1, len(selected), figsize=(3 * len(selected), 3.2), layout="constrained")
    saved = {"x1": xx, "x2": yy, "train_x": x, "train_y": y}
    for ax, (family, group) in zip(axes, selected.items()):
        ax.set(title=TITLES[family], xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        if group is None:
            ax.text(0.5, 0.5, "No model selected", transform=ax.transAxes, ha="center")
            continue
        scores, labels = group[0].grid_scores(grid)
        scores, labels = scores.reshape(xx.shape), labels.reshape(xx.shape)
        saved[f"{family}_scores"] = scores
        saved[f"{family}_labels"] = labels
        ax.contourf(xx, yy, labels, levels=[-0.5, 0.5, 1.5], cmap=REGIONS)
        ax.scatter(*x.T, c=y, s=1.5, alpha=0.38, linewidths=0, cmap=POINTS, vmin=0, vmax=1, rasterized=True)
        if labels.min() != labels.max():
            ax.contour(xx, yy, scores, levels=[0], colors="#24282c", linewidths=1.2)
    np.savez_compressed(output / f"grid_{name}.npz", **saved)
    save_plot(fig, output / f"boundaries_{name}.png")


def plot_curves(selected, output):
    specs = {
        "objective": "Regularized training objective", "val_bce": "Validation cross-entropy",
        "train_error": "Training classification error", "val_error": "Validation classification error",
    }
    fig, axes = plt.subplots(2, 2, figsize=(9, 5), layout="constrained")
    colors = ("#273342", "#75449d", "#137765", "#bf552b")
    for ax, (metric, title) in zip(axes.flat, specs.items()):
        runs = [*(selected["logistic"] or ()), *(selected["network"] or ())]
        for color, run in zip(colors, runs):
            family = run.result["family"]
            result = run.result
            history = result["history"]
            label = "Logistic" if family == "logistic" else f"ReLU seed {result['seed']}"
            ax.plot([row["step"] for row in history], [row[metric] for row in history],
                    label=label, color=color, lw=1.35)
        ax.set(title=title, xlabel="Full-gradient updates")
        ax.grid(alpha=0.2)
    if axes.flat[0].lines:
        axes.flat[0].legend(fontsize=8, frameon=False)
    save_plot(fig, output / "curves_xor.png")
