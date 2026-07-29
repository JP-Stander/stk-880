# Install packages if necessary:
# pip install numpy pandas matplotlib scikit-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# -------------------------------------------------------
# 1. Load the dataset
# -------------------------------------------------------
diabetes = load_diabetes(as_frame=True)

X = diabetes.data
y = diabetes.target

print("Predictor dimensions:", X.shape)
print("\nFirst five observations:")
print(X.head())


# -------------------------------------------------------
# 2. Divide data into training and testing sets
# -------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# -------------------------------------------------------
# 3. Specify candidate alpha values
# -------------------------------------------------------
alpha_values = np.logspace(-4, 4, 100)


# -------------------------------------------------------
# 4. Create the Ridge regression pipeline
# -------------------------------------------------------
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", RidgeCV(
        alphas=alpha_values,
        cv=10,
        scoring="neg_mean_squared_error"
    ))
])


# -------------------------------------------------------
# 5. Fit the model
# -------------------------------------------------------
ridge_pipeline.fit(X_train, y_train)


# -------------------------------------------------------
# 6. Generate predictions
# -------------------------------------------------------
y_pred = ridge_pipeline.predict(X_test)


# -------------------------------------------------------
# 7. Evaluate model performance
# -------------------------------------------------------
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r_squared = r2_score(y_test, y_pred)

best_alpha = ridge_pipeline.named_steps["ridge"].alpha_

print("\nRidge regression results")
print("------------------------")
print(f"Optimal alpha: {best_alpha:.6f}")
print(f"Mean squared error: {mse:.4f}")
print(f"Root mean squared error: {rmse:.4f}")
print(f"Mean absolute error: {mae:.4f}")
print(f"R-squared: {r_squared:.4f}")


# -------------------------------------------------------
# 8. Display the estimated coefficients
# -------------------------------------------------------
ridge_coefficients = ridge_pipeline.named_steps["ridge"].coef_

coefficient_table = pd.DataFrame({
    "Variable": X.columns,
    "Ridge coefficient": ridge_coefficients
})

coefficient_table["Absolute coefficient"] = (
    coefficient_table["Ridge coefficient"].abs()
)

coefficient_table = coefficient_table.sort_values(
    by="Absolute coefficient",
    ascending=False
)

print("\nRidge coefficients:")
print(coefficient_table.drop(columns="Absolute coefficient"))


# -------------------------------------------------------
# 9. Plot actual values against predicted values
# -------------------------------------------------------
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.7)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual values")
plt.ylabel("Predicted values")
plt.title("Ridge Regression: Actual versus Predicted Values")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
