"""
Experiment 12: Hierarchical (Agglomerative) Clustering vs K-Means
Dendrogram construction and clustering comparison on Iris Dataset.
"""

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def run_experiment():
    print("=" * 65)
    print("    HIERARCHICAL CLUSTERING & COMPARATIVE ANALYSIS")
    print("=" * 65)

    # 1. Dataset Loading and Scaling
    iris = load_iris()
    X = StandardScaler().fit_transform(iris.data)

    # 2. Dendrogram Visualization (Ward linkage)
    linkage_matrix = linkage(X, method="ward")

    plt.figure(figsize=(10, 5))
    dendrogram(linkage_matrix, truncate_mode="lastp", p=25, leaf_rotation=45, leaf_font_size=9)
    plt.title("Hierarchical Clustering Dendrogram (Ward Linkage)", fontsize=12, fontweight="bold")
    plt.xlabel("Cluster Size / Sample Index", fontsize=10)
    plt.ylabel("Euclidean Distance", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # 3. Model Fitting: Agglomerative vs K-Means (k=3)
    agg_clustering = AgglomerativeClustering(n_clusters=3)
    hier_labels = agg_clustering.fit_predict(X)

    kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
    km_labels = kmeans_model.fit_predict(X)

    # 4. Silhouette Score Comparison
    hier_sil = silhouette_score(X, hier_labels)
    km_sil = silhouette_score(X, km_labels)

    print("\nClustering Performance (Silhouette Score):")
    print(f"  - Agglomerative Hierarchical : {hier_sil:.4f}")
    print(f"  - K-Means Clustering         : {km_sil:.4f}")

    # 5. Visualizing Hierarchical Clusters
    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(
        X[:, 0], X[:, 1],
        c=hier_labels,
        cmap="plasma",
        edgecolor="k",
        s=60,
        alpha=0.85
    )
    plt.title("Hierarchical (Agglomerative) Clusters on Iris", fontsize=12, fontweight="bold")
    plt.xlabel(f"{iris.feature_names[0]} (Standardized)", fontsize=10)
    plt.ylabel(f"{iris.feature_names[1]} (Standardized)", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_experiment()
