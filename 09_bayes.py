"""
Experiment 09: Implementation of Naive Bayes Classifier
Multi-class Classification on Iris Flower Dataset.
"""

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def run_experiment():
    print("=" * 60)
    print("       GAUSSIAN NAIVE BAYES CLASSIFIER")
    print("=" * 60)

    # 1. Dataset Loading
    iris = load_iris()
    X, y = iris.data, iris.target

    print(f"Features: {iris.feature_names}")
    print(f"Target Classes: {iris.target_names}")
    print(f"Total Samples: {len(X)}")

    # 2. Stratified Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 3. Model Training
    nb_classifier = GaussianNB()
    nb_classifier.fit(X_train, y_train)

    # 4. Predictions & Metrics
    y_pred = nb_classifier.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro")
    rec = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "-" * 35)
    print(" Performance Evaluation")
    print("-" * 35)
    print(f"  Accuracy Score   : {acc * 100:.2f}%")
    print(f"  Precision (Macro): {prec:.4f}")
    print(f"  Recall (Macro)   : {rec:.4f}")
    print(f"  F1-Score (Macro) : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)


if __name__ == "__main__":
    run_experiment()
