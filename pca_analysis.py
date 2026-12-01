import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def apply_pca(data):

    pca_full = PCA()

    pca_full.fit(data)

    explained_variance = pca_full.explained_variance_ratio_

    print("\nExplained Variance:")
    
    for i, variance in enumerate(explained_variance):
        print(
            f"PC{i + 1}: "
            f"{variance * 100:.2f}%"
        )

    cumulative_variance = explained_variance.cumsum()

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(cumulative_variance) + 1),
        cumulative_variance,
        marker="o"
    )

    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Explained Variance")

    plt.grid(True)

    plt.savefig(
        "outputs/pca_variance.png"
    )

    plt.show()

    n_components = 3

    pca = PCA(
        n_components=n_components
    )

    reduced_data = pca.fit_transform(data)

    print(
        f"\nReduced Data Shape: "
        f"{reduced_data.shape}"
    )

    print(
        f"Variance Preserved: "
        f"{sum(pca.explained_variance_ratio_) * 100:.2f}%"
    )

    return reduced_data