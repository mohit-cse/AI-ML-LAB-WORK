"""
Experiment 11: Unsupervised Learning with K-Means Clustering
Clustering the Iris Dataset and evaluating with Silhouette Score.
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def run_experiment():
    print("=" * 55)
    print("         K-MEANS CLUSTERING ALGORITHM")
    print("=" * 55)

    # 1. Load Iris Dataset
    iris = load_iris()
    X_raw = iris.data

    # Standardize features for distance-based clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # 2. Fit K-Means Model
    n_clusters = 3
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    # 3. Clustering Metrics
    sil_score = silhouette_score(X_scaled, cluster_labels)
    inertia = kmeans.inertia_

    print(f"Number of Clusters (k) : {n_clusters}")
    print(f"Inertia (WCSS)         : {inertia:.3f}")
    print(f"Silhouette Score       : {sil_score:.4f}")

    # 4. Scatter Plot Visualization with Centroids
    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=cluster_labels,
        cmap="viridis",
        edgecolor="k",
        s=60,
        alpha=0.8,
        label="Data Points"
    )

    # Plot Centroids
    centroids = kmeans.cluster_centers_
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="red",
        marker="X",
        s=200,
        linewidths=2,
        label="Cluster Centroids"
    )

    plt.xlabel(f"{iris.feature_names[0]} (Standardized)", fontsize=10)
    plt.ylabel(f"{iris.feature_names[1]} (Standardized)", fontsize=10)
    plt.title(f"K-Means Clustering on Iris (k={n_clusters})", fontsize=12, fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_experiment()
