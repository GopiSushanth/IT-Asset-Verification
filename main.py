from data_preprocessing import load_and_preprocess_data
from pca_analysis import apply_pca
from clustering import perform_clustering
from cluster_analysis import analyze_clusters


print("=" * 60)
print("IT ASSET WIPE-VERIFICATION ANALYSIS")
print("=" * 60)


print("\nSTEP 1: Loading and preprocessing data...")

processed_data = load_and_preprocess_data()


print("\nSTEP 2: Applying PCA...")

reduced_data = apply_pca(
    processed_data
)


print("\nSTEP 3: Performing clustering...")

clusters = perform_clustering(
    reduced_data
)


print("\nSTEP 4: Analyzing clusters...")

summary = analyze_clusters(
    clusters
)


print("\nFinal Result:")

print(
    f"Total Assets: "
    f"{len(clusters)}"
)

print(
    f"Total Clusters: "
    f"{len(set(clusters))}"
)

print("\nProject completed successfully!")