import numpy as np

from classifiers.logistic import LogisticRegression
from classifiers.network import ReluNetwork
from metrics import prediction, sigmoid
from training import objective


SPLIT_SIZES = {"train": 6000, "val": 2000, "test": 1000}


def check_split(x, y, split):
    size = SPLIT_SIZES[split]
    assert x.shape == (size, 2) and y.shape == (size,), split
    assert np.isfinite(x).all() and np.isin(y, [0, 1]).all(), split
    return {"x_shape": list(x.shape), "y_shape": list(y.shape), "finite_x": True, "binary_y": True}


def check_standardization(x, constant):
    means = x.mean(axis=0)
    scales = x.std(axis=0, ddof=0)
    np.testing.assert_allclose(means, 0, atol=1e-12)
    np.testing.assert_allclose(scales, (~constant).astype(float), atol=1e-12)
    return {"mean": means.tolist(), "population_std": scales.tolist()}


def check_model(model, x, y):
    x, y = x[:8], y[:8]
    logits, cache = model.forward(x)
    separate = np.array([model.single_logit(row) for row in x])
    np.testing.assert_allclose(sigmoid(logits), sigmoid(separate), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(prediction(logits), prediction(separate))
    penalty = 0.001
    gradients = model.gradients(x, y, cache, penalty)
    assert gradients.keys() == model.params.keys()
    max_difference = 0.0
    for name, param in model.params.items():
        assert gradients[name].shape == param.shape
        for index in np.ndindex(param.shape):
            value = param[index]
            delta = 1e-5
            param[index] = value + delta
            plus = objective(model, y, model.logits(x), penalty)[1]
            param[index] = value - delta
            minus = objective(model, y, model.logits(x), penalty)[1]
            param[index] = value
            max_difference = max(max_difference, abs((plus - minus) / (2 * delta) - gradients[name][index]))
    assert max_difference < 1e-7
    return {
        "examples": len(x),
        "max_probability_difference": float(np.max(np.abs(sigmoid(logits) - sigmoid(separate)))),
        "gradient_shapes": {name: list(g.shape) for name, g in gradients.items()},
        "max_finite_difference_error": float(max_difference),
    }


def check_original_models(x, y):
    return {
        "logistic": check_model(LogisticRegression(x.shape[1]), x, y),
        **{f"network_{width}": check_model(ReluNetwork(x.shape[1], width, 0), x, y) for width in (2, 16)},
    }
