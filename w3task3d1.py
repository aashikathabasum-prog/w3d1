# Import libraries
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
# Load California Housing dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame
# Separate input and target variables
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Create three regression models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.01, max_iter=10000)
}
# Create empty list to store results
results = []
# Train and evaluate each model
for name, model in models.items():
    # Train model
    model.fit(X_train, y_train)
    # Predict values
    y_pred = model.predict(X_test)
    # Calculate evaluation metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    # Print model coefficients
    print("\n", name)
    print("Coefficients:", model.coef_)
    print("Intercept:", model.intercept_)
    # Store results
    results.append({
        "Model": name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2 Score": r2
    })
# Convert results into DataFrame
results_df = pd.DataFrame(results)
# Display comparison table
print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))
# Save results into CSV file
results_df.to_csv("regression_comparison.csv", index=False)
print("\nComparison Completed Successfully!")
print("Results saved as regression_comparison.csv")
