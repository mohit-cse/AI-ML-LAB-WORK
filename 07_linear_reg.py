"""
Experiment 07: Implementation of Linear Regression
Predicting Vehicle Fuel Efficiency (MPG) on Auto-MPG Dataset.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def run_experiment():
    print("=" * 60)
    print("      LINEAR REGRESSION MODEL EVALUATION")
    print("=" * 60)

    # 1. Fetch Auto-MPG dataset from OpenML
    print("\nFetching Auto-MPG dataset...")
    data = fetch_openml(name="autoMpg", version=1, as_frame=True, parser="auto")
    df = data.frame.dropna()

    target_col = "mpg"
    features = df.drop(columns=[target_col])
    target = df[target_col].astype(float)

    # Convert categorical variables using one-hot encoding
    X = pd.get_dummies(features, drop_first=True)
    y = target

    # 2. Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")

    # 3. Model Training
    regressor = LinearRegression()
    regressor.fit(X_train, y_train)

    # 4. Model Predictions & Evaluation
    y_pred = regressor.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n" + "-" * 35)
    print(" Performance Metrics")
    print("-" * 35)
    print(f"  R-squared (R2) Score : {r2:.4f}")
    print(f"  Mean Squared Error   : {mse:.4f}")
    print(f"  Root Mean Sq. Error  : {rmse:.4f}")
    print(f"  Model Intercept      : {regressor.intercept_:.4f}")

    # 5. Feature Coefficients Analysis
    coef_df = pd.Series(regressor.coef_, index=X.columns).sort_values(ascending=False)
    print("\n" + "-" * 35)
    print(" Top Feature Coefficients")
    print("-" * 35)
    print(coef_df.head(8).to_string())


if __name__ == "__main__":
    run_experiment()
