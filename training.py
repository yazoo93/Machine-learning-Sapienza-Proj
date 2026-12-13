from time import perf_counter

import numpy as np

from metrics import cross_entropy, error, prediction


def objective(model, y, logits, penalty):
    bce = cross_entropy(y, logits)
    squared_weights = sum(np.sum(model.params[name] ** 2) for name in model.weight_names)
    return bce, float(bce + penalty * squared_weights)


def train(model, train_split, val_split, learning_rate, penalty, updates=1000, interval=10):
    start = perf_counter()
    x, y = train_split
    x_val, y_val = val_split
    history = []
    failure = None
    last_valid = None
    previous_params = None
    for step in range(updates + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            logits, cache = model.forward(x)
            train_bce, loss = objective(model, y, logits, penalty)
            gradients = model.gradients(x, y, cache, penalty)
            finite = (
                np.isfinite(logits).all()
                and np.isfinite(loss)
                and all(np.isfinite(g).all() for g in gradients.values())
            )
            if finite:
                val_logits = model.logits(x_val)
                val_bce = cross_entropy(y_val, val_logits)
                finite = np.isfinite(val_logits).all() and np.isfinite(val_bce)
        if not finite:
            failure = {"step": step, "reason": "Nonfinite logits, loss or gradient"}
            if previous_params is not None:
                model.params = previous_params
            if last_valid is not None and history[-1] != last_valid:
                history.append(last_valid)
            break
        last_valid = {
            "step": step, "objective": loss,
            "train_bce": train_bce, "val_bce": val_bce,
            "train_error": error(y, prediction(logits)),
            "val_error": error(y_val, prediction(val_logits)),
        }
        if step % interval == 0 or step == updates:
            history.append(last_valid)
        if step < updates:
            previous_params = model.params
            model.params = {
                name: value - learning_rate * gradients[name]
                for name, value in model.params.items()
            }
    return history, failure, perf_counter() - start
