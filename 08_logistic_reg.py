"""
Experiment 08: Implementation of Logistic Regression
Binary Classification on Breast Cancer Diagnostic Dataset.
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, auc, classification_report, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def run_experiment():
    print("=" * 60)
    print("     LOGISTIC REGRESSION CLASSIFICATION")
    print("=" * 60)

    # 1. Dataset Loading
    dataset = load_breast_cancer()
    X, y = dataset.data, dataset.target

    print(f"Total Instances: {X.shape[0]} | Number of Features: {X.shape[1]}")
    print(f"Classes: {dataset.target_names}")

    # 2. Stratified Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Pipeline creation: Feature Scaling + Logistic Regression
    classifier_pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    )
    classifier_pipe.fit(X_train, y_train)

    # 4. Predictions & Probabilities
    y_pred = classifier_pipe.predict(X_test)
    y_probs = classifier_pipe.predict_proba(X_test)[:, 1]

    # 5. Model Evaluation
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)

    print("\n" + "-" * 40)
    print(" Model Evaluation Results")
    print("-" * 40)
    print(f"  Classification Accuracy : {acc * 100:.2f}%")
    print(f"  ROC Area Under Curve   : {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=dataset.target_names))

    # 6. Plot ROC Curve
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="#2b5c8f", lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5, label="Random Chance Baseline")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title("Receiver Operating Characteristic (ROC) - Breast Cancer", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_experiment()
