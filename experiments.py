from dataclasses import dataclass
from time import perf_counter

import numpy as np

from checks import check_model, check_original_models, check_split, check_standardization
from classifiers.logistic import LogisticRegression
from classifiers.network import ReluNetwork
from classifiers.svm import fit_linear_svm
from metrics import error, prediction, probability_metrics
from preprocessing import InputTransform, circle_features, original, xor_features
from selection import select, summarize
from training import train


DATASETS = ("linear", "xor", "circles")
CURVE_DATASET = "xor"
PREDICTION = (
    "An affine rule should represent the separable linear dataset well. XOR needs alternating "
    "regions and circles needs a closed contour, so a single half-plane cannot represent their "
    "underlying rules. This is a representational prediction, independent of how fast optimization runs."
)
SEEDS = (0, 1, 2)
PENALTIES = (0, 0.001, 0.01)
WIDTHS = (2, 16)
MAPS = {"xor": xor_features, "circles": circle_features}


@dataclass
class Run:
    model: object
    transform: InputTransform
    result: dict

    def evaluate(self, raw_x, y):
        x = self.transform(raw_x)
        if self.result["family"] == "svm":
            return {"error": error(y, self.model.predict(x)), "bce": None}
        return probability_metrics(y, self.model.logits(x))

    def grid_scores(self, raw_x):
        x = self.transform(raw_x)
        if self.result["family"] == "svm":
            return self.model.decision_function(x), self.model.predict(x)
        scores = self.model.logits(x)
        return scores, prediction(scores)


def run_gradient(model, family, params, transform, splits, rate, seed=None):
    run_id = ".".join([family, *(str(value) for value in params.values()), str(seed)])
    history, failure, seconds = train(model, *splits, rate, params["lambda"])
    result = {
        "id": run_id, "family": family, "params": params, "seed": seed,
        "failure": failure, "seconds": seconds, "history": history,
    }
    if history:
        for split in ("train", "val"):
            result[split] = {key: history[-1][f"{split}_{key}"] for key in ("error", "bce")}
    return Run(model, transform, result)


def logistic_grid(family, transform, splits):
    dimension = splits[0][0].shape[1]
    return [
        [run_gradient(LogisticRegression(dimension), family, {"lambda": penalty}, transform, splits, 0.1)]
        for penalty in PENALTIES
    ]


def network_grid(transform, splits):
    return [
        [
            run_gradient(ReluNetwork(2, width, seed), "network", {"h": width, "lambda": penalty},
                         transform, splits, 0.05, seed)
            for seed in SEEDS
        ]
        for width in WIDTHS for penalty in PENALTIES[:2]
    ]


def svm_grid(transform, splits):
    groups = []
    for c in (0.1, 1, 10):
        start = perf_counter()
        model = fit_linear_svm(*splits[0], c)
        result = {
            "id": f"svm.{c}", "family": "svm", "params": {"C": c}, "seed": None,
            "seconds": perf_counter() - start, "failure": None,
        }
        for split, (x, y) in zip(("train", "val"), splits):
            result[split] = {"error": error(y, model.predict(x)), "bce": None}
        groups.append([Run(model, transform, result)])
    return groups


def prepare(raw_splits, feature_map, evidence):
    transform = InputTransform.fit(raw_splits[0][0], feature_map)
    splits = [(transform(x), y) for x, y in raw_splits]
    evidence.update(check_standardization(splits[0][0], transform.standardizer.constant))
    evidence["fitted_mean"] = transform.standardizer.mean.tolist()
    evidence["fitted_scale"] = transform.standardizer.scale.tolist()
    return transform, splits


def fit_dataset(name, path):
    with np.load(path, allow_pickle=False) as arrays:
        raw = [(arrays[f"X_{key}"], arrays[f"y_{key}"]) for key in ("train", "val")]
    checks = {
        "splits": {key: check_split(*split, key) for key, split in zip(("train", "val"), raw)},
        "original": {},
    }
    transform, splits = prepare(raw, original, checks["original"])
    checks["original"]["models"] = check_original_models(*splits[0])
    mapped = None
    if name in MAPS:
        checks["mapped"] = {}
        mapped = prepare(raw, MAPS[name], checks["mapped"])
        x, y = mapped[1][0]
        checks["mapped"]["logistic"] = check_model(LogisticRegression(x.shape[1]), x, y)

    grids = {
        "logistic": logistic_grid("logistic", transform, splits),
        "svm": svm_grid(transform, splits),
        "network": network_grid(transform, splits),
    }
    ties = {
        "logistic": lambda params: (-params["lambda"],),
        "svm": lambda params: (params["C"],),
        "network": lambda params: (params["h"], -params["lambda"]),
    }
    if mapped is not None:
        grids["mapped"] = logistic_grid("mapped", *mapped)
        ties["mapped"] = ties["logistic"]
    selected = {family: select(grid, ties[family]) for family, grid in grids.items()}
    # Secondary comparison specified independently of the test set. At each width,
    # use the same validation rule and keep every seed of the chosen penalty.
    by_width = {
        str(width): select([group for group in grids["network"] if group[0].result["params"]["h"] == width],
                           ties["network"])
        for width in WIDTHS
    }
    candidates = [run.result for grid in grids.values() for group in grid for run in group]
    return raw[0], checks, candidates, selected, by_width


def evaluate_dataset(path, checks, selected, by_width):
    with np.load(path, allow_pickle=False) as arrays:
        x, y = arrays["X_test"], arrays["y_test"]
    checks["splits"]["test"] = check_split(x, y, "test")
    for group in (*selected.values(), *by_width.values()):
        for run in group or ():
            if "test" not in run.result:
                run.result["test"] = run.evaluate(x, y)
    return (
        {family: summarize(group) for family, group in selected.items()},
        {width: summarize(group) for width, group in by_width.items()},
    )
