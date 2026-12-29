# Import libraries
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
# Load California Housing dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame
# Display first five rows
print("Dataset:")
print(df.head())
# Separate input and output variables
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]
# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Create Linear Regression model
model = LinearRegression()
# Train the model
model.fit(X_train, y_train)
# Print coefficients
print("\nLinear Regression Coefficients:")
for feature, coefficient in zip(X.columns, model.coef_):
    print(feature, ":", coefficient)
# Print intercept
print("\nIntercept:", model.intercept_)
# Predict house prices
y_pred = model.predict(X_test)
print("\nFirst 10 Predicted Prices:")
print(y_pred[:10])
print("\nModel Training Completed Successfully!")
