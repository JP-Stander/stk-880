class LinearRegression:
    def __init__(self):
        self.intercept_ = None
        self.coef_ = None

    def fit(self, x, y):
        if not isinstance(x, (list, tuple)) or not isinstance(y, (list, tuple)):
            raise ValueError("x and y must be lists or tuples.")
        if len(x) != len(y):
            raise ValueError("x and y must have the same length.")
        if len(x) < 2:
            raise ValueError("At least two observations are required.")
        try:
            x = [float(v) for v in x]
            y = [float(v) for v in y]
        except (TypeError, ValueError):
            raise ValueError("All values in x and y must be numeric.")
        mean_x = sum(x) / len(x)
        mean_y = sum(y) / len(y)
        numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        denominator = sum((xi - mean_x) ** 2 for xi in x)
        if denominator == 0:
            raise ValueError("Cannot fit linear regression when all x values are identical.")
        self.coef_ = numerator / denominator
        self.intercept_ = mean_y - self.coef_ * mean_x
        return self

    def predict(self, x):
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("The model must be fitted before calling predict().")
        if not isinstance(x, (list, tuple)):
            raise ValueError("x must be a list or tuple.")
        try:
            x = [float(v) for v in x]
        except (TypeError, ValueError):
            raise ValueError("All values in x must be numeric.")
        return [self.intercept_ + self.coef_ * xi for xi in x]

    def score(self, x, y):
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("The model must be fitted before calling score().")
        if not isinstance(x, (list, tuple)) or not isinstance(y, (list, tuple)):
            raise ValueError("x and y must be lists or tuples.")
        if len(x) != len(y):
            raise ValueError("x and y must have the same length.")
        if len(x) == 0:
            raise ValueError("x and y must not be empty.")
        predictions = self.predict(x)
        y = [float(v) for v in y]
        mean_y = sum(y) / len(y)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, predictions))
        ss_tot = sum((yi - mean_y) ** 2 for yi in y)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1 - (ss_res / ss_tot)

if __name__ == "__main__":
    x_train = [1, 2, 3, 4, 5]
    y_train = [2, 4, 5, 4, 5]
    model = LinearRegression().fit(x_train, y_train)
    print("Intercept:", model.intercept_)
    print("Coefficient:", model.coef_)
    print("Predictions:", model.predict([6,7]))
    print("R²:", model.score(x_train, y_train))
