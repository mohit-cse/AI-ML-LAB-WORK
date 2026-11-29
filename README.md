
# AI & Machine Learning Lab Practical Experiments 🤖📊

A curated repository of practical experiments for the **Artificial Intelligence & Machine Learning (AI/ML)** laboratory curriculum. This repository covers foundational Python data science libraries, data preprocessing workflows, supervised learning (regression and classification), and unsupervised clustering techniques.

---

## 📌 Repository Overview

| Exp # | Script Name | Experiment Topic | Key Algorithms / Concepts | Dataset Used |
| :---: | :--- | :--- | :--- | :--- |
| **05** | [`05_libraries.py`](./05_libraries.py) | **Python Data Science Libraries** | Math, NumPy arrays, SciPy stats, Pandas DataFrames, Matplotlib & Seaborn visualizations | Synthetic Student Study Data |
| **06** | [`06_preprocessing.py`](./06_preprocessing.py) | **Data Preprocessing Techniques** | Mean/Mode Imputation, Label Encoding, Min-Max Feature Scaling | Custom Student Records |
| **07** | [`07_linear_reg.py`](./07_linear_reg.py) | **Linear Regression Analysis** | Simple/Multiple Linear Regression, One-Hot Encoding, $R^2$, MSE, RMSE | Auto-MPG (OpenML) |
| **08** | [`08_logistic_reg.py`](./08_logistic_reg.py) | **Logistic Regression Classifier** | Binary Classification Pipeline, StandardScaler, ROC-AUC Curve, Confusion Matrix | Breast Cancer Diagnostic (sklearn) |
| **09** | [`09_bayes.py`](./09_bayes.py) | **Gaussian Naive Bayes** | Multi-class Classification, Macro Precision, Recall, F1-Score | Iris Flower Dataset (sklearn) |
| **10** | [`10_tree_rf.py`](./10_tree_rf.py) | **Decision Tree vs Random Forest** | Comparative Study, Overfitting vs Ensembling, Feature Importances | Heart Disease Statlog (OpenML) |
| **11** | [`11_kmeans.py`](./11_kmeans.py) | **K-Means Clustering** | Unsupervised Centroid Clustering, Standard Scaling, Silhouette Score, Inertia (WCSS) | Iris Dataset (sklearn) |
| **12** | [`12_hierarchical.py`](./12_hierarchical.py) | **Hierarchical Clustering** | Agglomerative Clustering, Ward Linkage Dendrogram, Comparison with K-Means | Iris Dataset (sklearn) |

---

## 🛠️ Prerequisites & Installation

Make sure you have **Python 3.8+** installed. Install the necessary libraries using `pip`:

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn
```

---

## 🚀 How to Run the Experiments

Clone or download the repository to your local machine, open your terminal in the project directory, and execute any experiment:

```bash
# 1. Introduction to Libraries
python 05_libraries.py

# 2. Data Preprocessing (Imputation & Normalization)
python 06_preprocessing.py

# 3. Linear Regression (Auto MPG)
python 07_linear_reg.py

# 4. Logistic Regression & ROC Curve (Breast Cancer)
python 08_logistic_reg.py

# 5. Gaussian Naive Bayes Classifier (Iris)
python 09_bayes.py

# 6. Decision Tree vs Random Forest Comparison (Heart Disease)
python 10_tree_rf.py

# 7. K-Means Clustering & Centroid Plot (Iris)
python 11_kmeans.py

# 8. Hierarchical Clustering Dendrogram (Iris)
python 12_hierarchical.py
```

---

## 📑 Detailed Experiment Summaries

### Experiment 05: Core Data Science Libraries
- **Objective:** Get hands-on experience with Python's core numeric, statistical, and plotting libraries.
- **Output:** Statistical summaries (mean, standard deviation, mode), line plots for trend analysis, and kernel density estimation (KDE) distribution histograms.

### Experiment 06: Data Preprocessing
- **Objective:** Prepare raw, imperfect data for machine learning models.
- **Workflow:**
  1. Identifies missing entries (`NaN`).
  2. Imputes numerical attributes using feature mean and categorical attributes using feature mode.
  3. Transforms non-numerical nominal labels using `LabelEncoder`.
  4. Rescales numerical features to a uniform `[0, 1]` range with `MinMaxScaler`.

### Experiment 07: Linear Regression
- **Objective:** Predict continuous numeric targets using linear relationships.
- **Metrics Evaluated:**
  - $R^2$ Score (Coefficient of Determination)
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
  - Regression coefficients highlighting top positive and negative predictors.

### Experiment 08: Logistic Regression & ROC Analysis
- **Objective:** Perform binary classification with scaled features and evaluate predictive confidence.
- **Key Deliverables:**
  - Classification accuracy and complete confusion matrix.
  - Full Precision, Recall, and F1-score classification report.
  - Receiver Operating Characteristic (ROC) curve plot with Area Under Curve (AUC) metric.

### Experiment 09: Gaussian Naive Bayes
- **Objective:** Classify instances based on Bayes' theorem under feature independence assumptions.
- **Key Deliverables:** Macro-averaged precision, recall, and F1-score evaluation across multi-class targets.

### Experiment 10: Decision Tree vs Random Forest
- **Objective:** Compare single-tree performance against an ensemble of randomized decision trees.
- **Highlights:**
  - Evaluates both training and testing accuracy to identify overfitting tendencies.
  - Extracts and ranks the top feature importances driving model predictions.

### Experiment 11: K-Means Clustering
- **Objective:** Group unlabeled multi-dimensional data into distinct clusters.
- **Highlights:**
  - Standardizes data dimensions prior to distance calculation.
  - Computes within-cluster sum of squares (Inertia) and Silhouette coefficient.
  - Visualizes clusters with distinctly plotted centroids.

### Experiment 12: Hierarchical Clustering
- **Objective:** Construct hierarchical relationship trees (dendrograms) using agglomerative clustering.
- **Highlights:**
  - Builds dendrograms with Ward linkage to determine cluster cutoffs.
  - Side-by-side silhouette score comparison between Agglomerative and K-Means clustering.

---

## 📂 Project Structure

```text
AI-ML-LAB-WORK/
├── 05_libraries.py        # Lab 05: Python scientific libraries overview
├── 06_preprocessing.py    # Lab 06: Imputation, encoding & feature scaling
├── 07_linear_reg.py       # Lab 07: Linear regression on Auto MPG
├── 08_logistic_reg.py     # Lab 08: Logistic regression on Breast Cancer
├── 09_bayes.py            # Lab 09: Gaussian Naive Bayes on Iris
├── 10_tree_rf.py          # Lab 10: Decision tree vs random forest
├── 11_kmeans.py           # Lab 11: K-Means clustering on Iris
├── 12_hierarchical.py     # Lab 12: Agglomerative clustering & dendrogram
└── README.md              # Project documentation and lab manual
```

---

👨‍💻 Author
Name: Mohit Kumar
Department: B.Tech Computer Science & Engineering 
Course: Artificial Intelligence & Machine Learning Laboratory
