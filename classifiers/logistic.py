import numpy as np

from metrics import sigmoid


class LogisticRegression:
    weight_names = ("weights",)

    def __init__(self, dimension):
        self.params = {"weights": np.zeros(dimension), "bias": np.zeros(())}

    def logits(self, x):
        return x @ self.params["weights"] + self.params["bias"]

    def single_logit(self, row):
        return sum(weight * value for weight, value in zip(self.params["weights"], row)) + self.params["bias"]

    def gradients(self, x, y, forward, penalty):
        residual = (sigmoid(forward) - y) / y.size
        return {
            "weights": x.T @ residual + 2 * penalty * self.params["weights"],
            "bias": residual.sum(),
        }

    def forward(self, x):
        z = self.logits(x)
        return z, z
