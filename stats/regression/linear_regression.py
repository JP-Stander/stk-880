"""Simple ordinary least squares linear regression."""

from __future__ import annotations
import numpy as np
from typing import Sequence


class LinearRegression:
    """Ordinary least squares linear regression.

    Fits a model of the form ``y = intercept + slope . x`` for a single
    predictor using the closed-form least squares solution.
    """

    def __init__(self) -> None:
        self.slope: float | None = None
        self.intercept: float | None = None

    def fit(self, x: Sequence[float], y: Sequence[float]) -> "LinearRegression":
        """Fit the model to the given data.

        Args:
            x: Predictor values.
            y: Response values, same length as ``x``.

        Returns:
            The fitted estimator (``self``).
        """
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        n = len(x)
        if n < 2:
            raise ValueError("need at least two data points to fit")

        mean_x = sum(x) / n
        mean_y = sum(y) / n

        ss_xx = sum((xi - mean_x) ** 2 for xi in x)
        if ss_xx == 0:
            raise ValueError("x has zero variance; cannot fit a line")
        ss_xy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))

        self.slope = ss_xy / ss_xx
        self.intercept = mean_y - self.slope * mean_x
        return self

    def predict(self, x: Sequence[float]) -> list[float]:
        """Predict responses for the given predictor values."""
        self._check_fitted()
        return [self.intercept + self.slope * xi for xi in x]

    def score(self, x: Sequence[float], y: Sequence[float]) -> float:
        """Return the coefficient of determination (R^2)."""
        self._check_fitted()
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        mean_y = sum(y) / len(y)
        ss_tot = sum((yi - mean_y) ** 2 for yi in y)
        if ss_tot == 0:
            raise ValueError("y has zero variance; R^2 is undefined")
        predictions = self.predict(x)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, predictions))
        return 1 - ss_res / ss_tot

    def _check_fitted(self) -> None:
        if self.slope is None or self.intercept is None:
            raise RuntimeError("model is not fitted; call fit() first")


if __name__ == "__main__":
    model = LinearRegression()
    model.fit([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    print(f"slope={model.slope}, intercept={model.intercept}")
    print("predictions:", model.predict([6, 7]))
