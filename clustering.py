import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def perform_clustering(reduced_data):

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(
        reduced_data
    )

    silhouette = silhouette_score(
        reduced_data,
        clusters
    )

    print(
        f"\nSilhouette Score: "
        f"{silhouette:.3f}"
    )

    print("\nCluster Distribution:")

    for cluster in range(3):

        count = sum(
            clusters == cluster
        )

        print(
            f"Cluster {cluster}: "
            f"{count} assets"
        )

    plt.figure(figsize=(8, 6))

    plt.scatter(
        reduced_data[:, 0],
        reduced_data[:, 1],
        c=clusters,
        s=60
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.title(
        "IT Asset Verification Clusters"
    )

    plt.grid(True)

    plt.savefig(
        "outputs/cluster_plot.png"
    )

    plt.show()

    return clusters