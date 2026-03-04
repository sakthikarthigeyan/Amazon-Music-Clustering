import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

# -------------------------------
# 1. Load Dataset
# -------------------------------

def load_data(path):
    df = pd.read_csv(path)
    print("Dataset Shape:", df.shape)
    print("\nColumns:\n", df.columns)
    print("\nMissing Values:\n", df.isnull().sum())
    return df


# -------------------------------
# 2. Preprocessing
# -------------------------------

def preprocess_data(df):
    df = df.drop_duplicates()

    feature_cols = [
        'danceability', 'energy', 'loudness', 'speechiness',
        'acousticness', 'instrumentalness', 'liveness',
        'valence', 'tempo', 'duration_ms'
    ]

    X = df[feature_cols]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return df, X_scaled, feature_cols


# -------------------------------
# 3. Elbow Method
# -------------------------------

def plot_elbow(X_scaled):
    inertia = []
    K_range = range(2, 11)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X_scaled)
        inertia.append(kmeans.inertia_)

    plt.figure()
    plt.plot(K_range, inertia, marker='o')
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.savefig("output/elbow_plot.png")
    plt.show()


# -------------------------------
# 4. Apply KMeans
# -------------------------------

def apply_kmeans(X_scaled, n_clusters=4):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, labels)
    db_score = davies_bouldin_score(X_scaled, labels)

    print("\nSilhouette Score:", sil_score)
    print("Davies-Bouldin Index:", db_score)

    return labels


# -------------------------------
# 5. PCA Visualization
# -------------------------------

def visualize_clusters(X_scaled, labels):
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)

    plt.figure()
    plt.scatter(components[:, 0], components[:, 1], c=labels)
    plt.title("Cluster Visualization using PCA")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.savefig("output/pca_clusters.png")
    plt.show()


# -------------------------------
# 6. Cluster Interpretation
# -------------------------------

def interpret_clusters(df, feature_cols):
    cluster_profile = df.groupby("Cluster")[feature_cols].mean()
    print("\nCluster Feature Means:\n")
    print(cluster_profile)

    cluster_profile.to_csv("output/cluster_profiles.csv")


# -------------------------------
# 7. Main Function
# -------------------------------

def main():
    df = load_data("data/single_genre_artists.csv")

    df, X_scaled, feature_cols = preprocess_data(df)

    plot_elbow(X_scaled)

    labels = apply_kmeans(X_scaled, n_clusters=4)

    df["Cluster"] = labels

    visualize_clusters(X_scaled, labels)

    interpret_clusters(df, feature_cols)

    df.to_csv("output/final_clustered_songs.csv", index=False)

    print("\nClustering Completed Successfully!")


if __name__ == "__main__":
    main()