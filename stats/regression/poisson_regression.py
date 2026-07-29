
import math


class PoissonRegression:
    """Poisson Regression fit via Newton-Raphson (IRLS).

    Model: log(E[y | x]) = beta_0 + beta_1 * x_1 + ... + beta_p * x_p
    """

    def __init__(self):
        self.coefficients = None
        self.n_features = None
        self.fitted = False

    # ------------------------------------------------------------------
    # Internal linear algebra helpers (pure Python, no NumPy)
    # ------------------------------------------------------------------
    @staticmethod
    def _matmul(a, b):
        rows_a, cols_a = len(a), len(a[0])
        rows_b, cols_b = len(b), len(b[0])
        if cols_a != rows_b:
            raise ValueError("Matrix dimensions do not match for multiplication.")
        result = [[0.0] * cols_b for _ in range(rows_a)]
        for i in range(rows_a):
            for k in range(cols_a):
                if a[i][k] == 0.0:
                    continue
                for j in range(cols_b):
                    result[i][j] += a[i][k] * b[k][j]
        return result

    @staticmethod
    def _transpose(a):
        return [list(row) for row in zip(*a)]

    @staticmethod
    def _solve(a, b):
        """Solve the linear system A x = b using Gauss-Jordan elimination
        with partial pivoting. A is a square matrix (list of lists), b is
        a column vector (list of lists with one column).
        """
        n = len(a)
        # Build augmented matrix
        aug = [row[:] + [b[i][0]] for i, row in enumerate(a)]

        for col in range(n):
            # Partial pivoting
            pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
            if abs(aug[pivot_row][col]) < 1e-12:
                raise ValueError(
                    "Singular matrix encountered while solving the "
                    "normal equations; check for collinear features."
                )
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

            pivot_val = aug[col][col]
            aug[col] = [val / pivot_val for val in aug[col]]

            for r in range(n):
                if r != col:
                    factor = aug[r][col]
                    if factor != 0.0:
                        aug[r] = [
                            aug[r][c] - factor * aug[col][c] for c in range(n + 1)
                        ]

        return [[aug[i][n]] for i in range(n)]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, X, y, max_iter=100, tol=1e-6):
        """Fit the Poisson regression model.

        Parameters
        ----------
        X : list of list of float
            Training feature matrix of shape (n_samples, n_features).
        y : list of float/int
            Non-negative integer response counts of shape (n_samples,).
        max_iter : int
            Maximum number of Newton-Raphson iterations.
        tol : float
            Convergence tolerance on the change in coefficients.

        Returns
        -------
        self
        """
        if not isinstance(X, list) or len(X) == 0:
            raise ValueError("X must be a non-empty list of lists.")
        if not isinstance(y, list) or len(y) == 0:
            raise ValueError("y must be a non-empty list.")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")

        n_samples = len(X)
        row_lengths = {len(row) for row in X}
        if len(row_lengths) != 1:
            raise ValueError("All rows in X must have the same number of features.")
        n_features = row_lengths.pop()
        if n_features == 0:
            raise ValueError("X must have at least one feature.")

        for value in y:
            if not isinstance(value, (int, float)):
                raise ValueError("All values in y must be numeric.")
            if value < 0:
                raise ValueError("Poisson regression requires non-negative counts.")

        # Design matrix with intercept column of ones
        design = [[1.0] + [float(v) for v in row] for row in X]
        y_col = [[float(v)] for v in y]

        n_params = n_features + 1
        beta = [[0.0] for _ in range(n_params)]

        for iteration in range(max_iter):
            eta = self._matmul(design, beta)  # linear predictor
            mu = []
            for row in eta:
                z = row[0]
                # Guard against overflow in exp
                z = min(z, 700.0)
                mu.append([math.exp(z)])

            # Weight matrix diagonal = mu (variance function for Poisson)
            # Build X^T W X and X^T (y - mu) without forming full W matrix
            xtwx = [[0.0] * n_params for _ in range(n_params)]
            xtwz = [[0.0] for _ in range(n_params)]

            for i in range(n_samples):
                w_i = mu[i][0]
                resid_i = y_col[i][0] - mu[i][0]
                xi = design[i]
                for j in range(n_params):
                    xtwz[j][0] += xi[j] * resid_i
                    if xi[j] == 0.0:
                        continue
                    for k in range(n_params):
                        xtwx[j][k] += xi[j] * w_i * xi[k]

            try:
                delta = self._solve(xtwx, xtwz)
            except ValueError as exc:
                raise ValueError(f"Failed to fit model: {exc}") from exc

            beta = [[beta[i][0] + delta[i][0]] for i in range(n_params)]

            max_change = max(abs(delta[i][0]) for i in range(n_params))
            if max_change < tol:
                break

        self.coefficients = [row[0] for row in beta]
        self.n_features = n_features
        self.fitted = True
        return self

    def predict(self, X):
        """Predict expected counts (mu = exp(X @ beta)) for new inputs."""
        if not self.fitted:
            raise RuntimeError("Model must be fit before calling predict().")
        if not isinstance(X, list) or len(X) == 0:
            raise ValueError("X must be a non-empty list of lists.")

        predictions = []
        for row in X:
            if len(row) != self.n_features:
                raise ValueError(
                    f"Expected {self.n_features} features, got {len(row)}."
                )
            eta = self.coefficients[0]
            for j, value in enumerate(row):
                eta += self.coefficients[j + 1] * value
            eta = min(eta, 700.0)
            predictions.append(math.exp(eta))
        return predictions

    def score(self, X, y):
        """Return McFadden's pseudo R^2 as a goodness-of-fit metric.

        Compares the fitted model's log-likelihood to that of a
        null (intercept-only) model.
        """
        if not self.fitted:
            raise RuntimeError("Model must be fit before calling score().")
        if not isinstance(X, list) or len(X) == 0:
            raise ValueError("X must be a non-empty list of lists.")
        if not isinstance(y, list) or len(y) == 0:
            raise ValueError("y must be a non-empty list.")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")
        for value in y:
            if value < 0:
                raise ValueError("Poisson regression requires non-negative counts.")

        mu = self.predict(X)

        def log_likelihood(mu_values, y_values):
            ll = 0.0
            for mu_i, y_i in zip(mu_values, y_values):
                if mu_i <= 0.0:
                    mu_i = 1e-12
                ll += y_i * math.log(mu_i) - mu_i - math.lgamma(y_i + 1.0)
            return ll

        ll_model = log_likelihood(mu, y)

        y_mean = sum(y) / len(y)
        mu_null = [y_mean] * len(y)
        ll_null = log_likelihood(mu_null, y)

        if ll_null == 0.0:
            raise ValueError("Null model log-likelihood is zero; cannot score.")

        pseudo_r2 = 1.0 - (ll_model / ll_null)
        return pseudo_r2


if __name__ == "__main__":
    # Small hard-coded example: counts depend on a single predictor
    X_train = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]]
    y_train = [2, 3, 6, 7, 9, 15, 18, 24]

    model = PoissonRegression()
    model.fit(X_train, y_train)

    print("Fitted coefficients (intercept, slope):", model.coefficients)

    X_test = [[2.5], [6.5]]
    predictions = model.predict(X_test)
    print("Predictions for X_test:", predictions)

    pseudo_r2 = model.score(X_train, y_train)
    print("McFadden's pseudo R^2 on training data:", pseudo_r2)
    
    