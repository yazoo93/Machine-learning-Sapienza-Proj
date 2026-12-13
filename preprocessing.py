from dataclasses import dataclass

import numpy as np


def original(x):
    return x


def xor_features(x):
    return np.column_stack((x, x[:, 0] * x[:, 1]))


def circle_features(x):
    return np.column_stack((x, np.sum(x ** 2, axis=1)))


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray
    constant: np.ndarray

    @classmethod
    def fit(cls, x):
        scale = x.std(axis=0, ddof=0)
        constant = scale == 0
        return cls(x.mean(axis=0), np.where(constant, 1, scale), constant)

    def transform(self, x):
        return (x - self.mean) / self.scale


@dataclass
class InputTransform:
    feature_map: object
    standardizer: Standardizer

    @classmethod
    def fit(cls, x, feature_map):
        return cls(feature_map, Standardizer.fit(feature_map(x)))

    def __call__(self, x):
        return self.standardizer.transform(self.feature_map(x))
