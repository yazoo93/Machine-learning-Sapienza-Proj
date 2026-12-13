import numpy as np

from metrics import sigmoid


class ReluNetwork:
    weight_names = ("w1", "w2")

    def __init__(self, dimension, width, seed):
        rng = np.random.default_rng(seed)
        self.params = {
            "w1": rng.normal(0, np.sqrt(2 / dimension), size=(width, dimension)),
            "b1": np.zeros(width),
            "w2": rng.normal(0, np.sqrt(1 / width), size=(1, width)),
            "b2": np.zeros(1),
        }

    def forward(self, x):
        p = self.params
        hidden = np.maximum(0, x @ p["w1"].T + p["b1"])
        logits = (hidden @ p["w2"].T + p["b2"])[:, 0]
        return logits, (logits, hidden)

    def logits(self, x):
        return self.forward(x)[0]

    def single_logit(self, row):
        p = self.params
        hidden = [
            max(0, sum(weight * value for weight, value in zip(weights, row)) + bias)
            for weights, bias in zip(p["w1"], p["b1"])
        ]
        return sum(weight * value for weight, value in zip(p["w2"][0], hidden)) + p["b2"][0]

    def gradients(self, x, y, forward, penalty):
        logits, hidden = forward
        p = self.params
        output_delta = ((sigmoid(logits) - y) / y.size)[:, None]
        hidden_delta = (output_delta @ p["w2"]) * (hidden > 0)
        return {
            "w1": hidden_delta.T @ x + 2 * penalty * p["w1"],
            "b1": hidden_delta.sum(axis=0),
            "w2": output_delta.T @ hidden + 2 * penalty * p["w2"],
            "b2": output_delta.sum(axis=0),
        }
