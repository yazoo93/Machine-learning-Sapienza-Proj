import numpy as np


def sigmoid(logits):
    return np.exp(-np.logaddexp(0, -logits))


def prediction(logits):
    return (logits >= 0).astype(int)


def error(y, predicted):
    return float(np.mean(y != predicted))


def cross_entropy(y, logits):
    return float(np.mean(np.logaddexp(0, np.where(y == 1, -logits, logits))))


def probability_metrics(y, logits):
    return {"error": error(y, prediction(logits)), "bce": cross_entropy(y, logits)}
