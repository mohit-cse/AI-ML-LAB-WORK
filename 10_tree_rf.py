"""
Experiment 10: Decision Tree vs Random Forest Classifier
Comparative study on the Heart Disease (Statlog) Dataset.
"""

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def run_experiment():
    print("=" * 65)
    print("   COMPARISON: DECISION TREE VS RANDOM FOREST ENSEMBLE")
    print("=" * 65)

    # 1. Dataset Acquisition
    print("\nLoading Heart Statlog dataset from OpenML...")
    dataset = fetch_openml(name="heart-statlog", version=1, as_frame=True, parser="auto")
    df = dataset.frame.dropna()

    target_name = dataset.target.name
    X_raw = df.drop(columns=[target_name])
    y = df[target_name]

    # One-hot encode any categorical variables
    X = pd.get_dummies(X_raw, drop_first=True)

    # 2. Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Features: {X.shape[1]} | Train samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")

    # 3. Decision Tree Classifier
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)

    dt_train_acc = dt_model.score(X_train, y_train)
    dt_test_acc = accuracy_score(y_test, dt_model.predict(X_test))

    # 4. Random Forest Classifier
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    rf_train_acc = rf_model.score(X_train, y_train)
    rf_test_acc = accuracy_score(y_test, rf_model.predict(X_test))

    # 5. Performance Comparison Summary
    print("\n" + "=" * 50)
    print(f"{'Model':<20} | {'Train Accuracy':<14} | {'Test Accuracy':<14}")
    print("-" * 50)
    print(f"{'Decision Tree':<20} | {dt_train_acc * 100:>12.2f}% | {dt_test_acc * 100:>12.2f}%")
    print(f"{'Random Forest':<20} | {rf_train_acc * 100:>12.2f}% | {rf_test_acc * 100:>12.2f}%")
    print("=" * 50)

    # 6. Feature Importance from Random Forest
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 8 Most Important Features (Random Forest):")
    for rank, (feat, score) in enumerate(importances.head(8).items(), 1):
        print(f"  {rank}. {feat:<25} : {score:.4f}")


if __name__ == "__main__":
    run_experiment()
