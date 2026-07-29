#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""Pure Python implementation of the K-means clustering algorithm."""

import math
import random
from typing import List, Optional, Sequence, Union

Number = Union[int, float]


class KMeansClustering:
    """Group numerical observations into K clusters."""

    def __init__(
        self,
        n_clusters: int = 2,
        max_iterations: int = 100,
        tolerance: float = 1e-4,
        random_state: Optional[int] = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.random_state = random_state

        self.cluster_centers_: Optional[List[List[float]]] = None
        self.labels_: Optional[List[int]] = None
        self.inertia_: Optional[float] = None
        self.n_features_: Optional[int] = None

    @staticmethod
    def _validate_data(
        data: Sequence[Sequence[Number]],
        expected_features: Optional[int] = None,
    ) -> List[List[float]]:
        if isinstance(data, (str, bytes)) or not isinstance(data, Sequence):
            raise ValueError("Input data must be a sequence of observations.")

        if len(data) == 0:
            raise ValueError("Input data must contain at least one observation.")

        validated_data: List[List[float]] = []

        for row_index, row in enumerate(data):
            if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
                raise ValueError(
                    f"Observation at index {row_index} must be a sequence."
                )

            if len(row) == 0:
                raise ValueError("Observations must contain at least one feature.")

            validated_row: List[float] = []

            for column_index, value in enumerate(row):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        "All feature values must be numeric. "
                        f"Invalid value at row {row_index}, "
                        f"column {column_index}."
                    )

                numeric_value = float(value)

                if not math.isfinite(numeric_value):
                    raise ValueError(
                        "All feature values must be finite. "
                        f"Invalid value at row {row_index}, "
                        f"column {column_index}."
                    )

                validated_row.append(numeric_value)

            if validated_data and len(validated_row) != len(validated_data[0]):
                raise ValueError(
                    "All observations must contain the same number of features."
                )

            validated_data.append(validated_row)

        feature_count = len(validated_data[0])

        if expected_features is not None and feature_count != expected_features:
            raise ValueError(
                f"Expected {expected_features} features per observation, "
                f"but received {feature_count}."
            )

        return validated_data

    def _validate_parameters(self, observation_count: int) -> None:
        if isinstance(self.n_clusters, bool) or not isinstance(
            self.n_clusters, int
        ):
            raise ValueError("n_clusters must be an integer.")

        if self.n_clusters < 1:
            raise ValueError("n_clusters must be at least 1.")

        if self.n_clusters > observation_count:
            raise ValueError(
                "n_clusters cannot be greater than the number of observations."
            )

        if isinstance(self.max_iterations, bool) or not isinstance(
            self.max_iterations, int
        ):
            raise ValueError("max_iterations must be an integer.")

        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        if isinstance(self.tolerance, bool) or not isinstance(
            self.tolerance, (int, float)
        ):
            raise ValueError("tolerance must be numeric.")

        if not math.isfinite(float(self.tolerance)):
            raise ValueError("tolerance must be finite.")

        if self.tolerance < 0:
            raise ValueError("tolerance cannot be negative.")

        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, int)
        ):
            raise ValueError("random_state must be an integer or None.")

    @staticmethod
    def _squared_distance(
        first_point: Sequence[float],
        second_point: Sequence[float],
    ) -> float:
        return sum(
            (first_value - second_value) ** 2
            for first_value, second_value in zip(first_point, second_point)
        )

    def _nearest_center(
        self,
        observation: Sequence[float],
        centers: Sequence[Sequence[float]],
    ) -> int:
        distances = [
            self._squared_distance(observation, center) for center in centers
        ]
        return min(range(len(distances)), key=distances.__getitem__)

    def _calculate_centers(
        self,
        data: Sequence[Sequence[float]],
        labels: Sequence[int],
        previous_centers: Sequence[Sequence[float]],
    ) -> List[List[float]]:
        feature_count = len(data[0])
        new_centers: List[List[float]] = []

        for cluster_index in range(self.n_clusters):
            cluster_points = [
                observation
                for observation, label in zip(data, labels)
                if label == cluster_index
            ]

            if not cluster_points:
                new_centers.append(list(previous_centers[cluster_index]))
                continue

            center = [
                sum(point[feature_index] for point in cluster_points)
                / len(cluster_points)
                for feature_index in range(feature_count)
            ]
            new_centers.append(center)

        return new_centers

    def fit(self, data: Sequence[Sequence[Number]]) -> "KMeansClustering":
        """Fit the K-means model to numerical observations."""
        validated_data = self._validate_data(data)
        self._validate_parameters(len(validated_data))

        self.n_features_ = len(validated_data[0])

        random_generator = random.Random(self.random_state)
        initial_indices = random_generator.sample(
            range(len(validated_data)),
            self.n_clusters,
        )
        centers = [
            list(validated_data[index]) for index in initial_indices
        ]

        labels: List[int] = []

        for _ in range(self.max_iterations):
            labels = [
                self._nearest_center(observation, centers)
                for observation in validated_data
            ]

            new_centers = self._calculate_centers(
                validated_data,
                labels,
                centers,
            )

            maximum_shift = max(
                math.sqrt(self._squared_distance(old_center, new_center))
                for old_center, new_center in zip(centers, new_centers)
            )

            centers = new_centers

            if maximum_shift <= self.tolerance:
                break

        labels = [
            self._nearest_center(observation, centers)
            for observation in validated_data
        ]

        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = sum(
            self._squared_distance(observation, centers[label])
            for observation, label in zip(validated_data, labels)
        )

        return self

    def predict(self, data: Sequence[Sequence[Number]]) -> List[int]:
        """Return the nearest cluster index for each observation."""
        if self.cluster_centers_ is None or self.n_features_ is None:
            raise RuntimeError("The model must be fitted before prediction.")

        validated_data = self._validate_data(
            data,
            expected_features=self.n_features_,
        )

        return [
            self._nearest_center(observation, self.cluster_centers_)
            for observation in validated_data
        ]

    def score(self, data: Sequence[Sequence[Number]]) -> float:
        """Return negative within-cluster sum of squared distances."""
        if self.cluster_centers_ is None or self.n_features_ is None:
            raise RuntimeError("The model must be fitted before scoring.")

        validated_data = self._validate_data(
            data,
            expected_features=self.n_features_,
        )
        labels = [
            self._nearest_center(observation, self.cluster_centers_)
            for observation in validated_data
        ]

        inertia = sum(
            self._squared_distance(
                observation,
                self.cluster_centers_[label],
            )
            for observation, label in zip(validated_data, labels)
        )

        return -inertia


if __name__ == "__main__":
    sample_data = [
        [1.0, 1.0],
        [1.5, 2.0],
        [3.0, 4.0],
        [5.0, 7.0],
        [3.5, 5.0],
        [4.5, 5.0],
        [3.5, 4.5],
    ]

    model = KMeansClustering(n_clusters=2, random_state=42)
    model.fit(sample_data)

    print("Cluster centers:", model.cluster_centers_)
    print("Training labels:", model.labels_)
    print("Predictions:", model.predict([[1.0, 2.0], [5.0, 6.0]]))
    print("Score:", model.score(sample_data))

