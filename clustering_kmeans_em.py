import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

def run_kmeans(data, n_clusters=2):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data)
    silhouette = silhouette_score(data, labels)
    inertia = kmeans.inertia_
    return labels, silhouette, inertia

def run_em(data, n_components=2):
    gmm = GaussianMixture(n_components=n_components, random_state=42)
    labels = gmm.fit_predict(data)
    silhouette = silhouette_score(data, labels)
    log_likelihood = gmm.score(data)
    return labels, silhouette, log_likelihood

def plot_elbow_and_silhouette(data, max_k=10, save_filename='elbow_silhouette.png'):
    """
    绘制肘部法则图（SSE）和轮廓系数图
    """
    folder = '/Users/lvlu/PycharmProjects/HeartDisease_Unsupervised/result'
    save_path = os.path.join(folder, save_filename)

    ks = range(2, max_k + 1)
    inertias = []
    silhouettes = []

    for k in ks:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(data)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(data, labels))

    plt.figure(figsize=(14, 5))

    # 1. 肘部法则图 (Inertia/SSE)
    plt.subplot(1, 2, 1)
    plt.plot(ks, inertias, 'bo-', markersize=8)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia (SSE)')
    plt.title('Elbow Method (SSE vs k)')
    plt.grid(True)

    # 2. 轮廓系数图
    plt.subplot(1, 2, 2)
    plt.plot(ks, silhouettes, 'ro-', markersize=8)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Coefficient')
    plt.title('Silhouette Score vs k')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    # 根据轮廓系数返回推荐的 k
    best_k = ks[np.argmax(silhouettes)]
    return best_k, silhouettes[np.argmax(silhouettes)]

def visualize_clustering(df, labels, top_features, title, save_filename):
    folder = '/Users/lvlu/PycharmProjects/HeartDisease_Unsupervised/result'
    save_path = os.path.join(folder, save_filename)

    plt.figure(figsize=(10, 6))
    x_data = df[top_features[0]] + np.random.normal(0, 0.08, size=len(df))
    y_data = df[top_features[1]] + np.random.normal(0, 0.08, size=len(df))
    sns.scatterplot(x=x_data, y=y_data, hue=labels, palette='viridis', s=100, alpha=0.8)
    plt.title(title, fontsize=14)
    plt.xlabel(top_features[0])
    plt.ylabel(top_features[1])
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(title='Cluster')
    plt.savefig(save_path)
    plt.close()