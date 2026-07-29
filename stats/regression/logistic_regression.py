#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 29 19:25:25 2026

@author: yvonnedippenaar
"""

from math import exp, log


class LogisticRegression:
    def __init__(self):
        self.weights = None
        self.bias = None

    def _validate_features(self, x):
        if not isinstance(x, list) or len(x) == 0:
            raise ValueError("X must be a non-empty list of feature vectors.")

        n_features = None
        for row in x:
            if not isinstance(row, list) or len(row) == 0:
                raise ValueError(
                    "Each feature vector must be a non-empty list of numbers."
                )
            if n_features is None:
                n_features = len(row)
            elif len(row) != n_features:
                raise ValueError(
                    "All feature vectors must have the same number of features."
                )
            for value in row:
                if not isinstance(value, (int, float)):
                    raise ValueError("Features must be numeric.")

        return n_features

    def _validate_labels(self, y, n_samples):
        if not isinstance(y, list):
            raise ValueError("y must be a list.")
        if len(y) != n_samples:
            raise ValueError("X and y must contain the same number of samples.")
        for value in y:
            if value not in (0, 1):
                raise ValueError("Labels must be binary (0 or 1).")

    @staticmethod
    def _sigmoid(z):
        if z >= 0:
            return 1.0 / (1.0 + exp(-z))
        exp_z = exp(z)
        return exp_z / (1.0 + exp_z)

    @staticmethod
    def _dot(a, b):
        total = 0.0
        for x, y in zip(a, b):
            total += x * y
        return total

    def fit(self, x, y, learning_rate=0.1, epochs=1000):
        n_features = self._validate_features(x)
        self._validate_labels(y, len(x))

        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer.")

        self.weights = [0.0] * n_features
        self.bias = 0.0

        n_samples = len(x)

        for _ in range(epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0

            for features, target in zip(x, y):
                linear = self._dot(self.weights, features) + self.bias
                prediction = self._sigmoid(linear)
                error = prediction - target

                for j in range(n_features):
                    grad_w[j] += error * features[j]
                grad_b += error

            for j in range(n_features):
                self.weights[j] -= (
                    learning_rate * grad_w[j] / n_samples
                )
            self.bias -= learning_rate * grad_b / n_samples

        return self

    def predict(self, x):
        if self.weights is None or self.bias is None:
            raise RuntimeError("The model must be fitted before calling predict.")

        n_features = self._validate_features(x)

        if n_features != len(self.weights):
            raise ValueError(
                "Feature dimension does not match the fitted model."
            )

        predictions = []

        for features in x:
            probability = self._sigmoid(
                self._dot(self.weights, features) + self.bias
            )
            predictions.append(1 if probability >= 0.5 else 0)

        return predictions

    def score(self, x, y):
        if self.weights is None or self.bias is None:
            raise RuntimeError("The model must be fitted before calling score.")

        self._validate_labels(y, len(x))
        predictions = self.predict(x)

        correct = 0
        for pred, target in zip(predictions, y):
            if pred == target:
                correct += 1

        return correct / len(y)


if __name__ == "__main__":
    x_train = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    y_train = [0, 0, 0, 1]

    model = LogisticRegression()
    model.fit(x_train, y_train, learning_rate=0.5, epochs=2000)

    predictions = model.predict(x_train)
    accuracy = model.score(x_train, y_train)

    print("Predictions:", predictions)
    print("Accuracy:", accuracy)