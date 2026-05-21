import os

import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA, FastICA
from sklearn.random_projection import GaussianRandomProjection
import seaborn as sns

def run_pca(X_scaled, n_components=2):
    """
    执行 PCA 主成分分析
    """
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # 计算累计解释方差比
    explained_variance = np.sum(pca.explained_variance_ratio_)

    print("-" * 20)
    print(f"执行 PCA (n_components={n_components}):")
    print(f"累计解释方差比: {explained_variance:.4f}")

    return X_pca, pca


def run_ica(X_scaled, n_components=2):
    """
    执行 ICA 独立成分分析
    """
    ica = FastICA(n_components=n_components, random_state=42, max_iter=1000)
    X_ica = ica.fit_transform(X_scaled)

    print("-" * 20)
    print(f"执行 ICA (n_components={n_components}):")
    print("ICA 成分提取完成。")

    return X_ica, ica


def run_rp(X_scaled, n_components=2):
    """
    执行 Gaussian Random Projection 随机投影
    """
    # 确保组件数不会超过特征总数
    n_features = X_scaled.shape[1]
    if n_components > n_features:
        n_components = n_features

    rp = GaussianRandomProjection(n_components=n_components, random_state=42)
    X_rp = rp.fit_transform(X_scaled)

    print("-" * 20)
    print(f"执行 Random Projection (n_components={n_components}):")
    print("随机投影映射完成。")

    return X_rp, rp


def visualize_dim_reduction(X_scaled, y, title_suffix=""):
    folder = '/Users/lvlu/PycharmProjects/HeartDisease_Unsupervised/result'
    # 1. 执行降维
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    ica = FastICA(n_components=2, random_state=42)
    X_ica = ica.fit_transform(X_scaled)

    grp = GaussianRandomProjection(n_components=2, random_state=42)
    X_grp = grp.fit_transform(X_scaled)

    # 2. 开始绘图
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    methods = [X_pca, X_ica, X_grp]
    titles = ['PCA (Variance Maximization)', 'ICA (Signal Independence)', 'Random Projection (JL Lemma)']

    for i, (X_red, title) in enumerate(zip(methods, titles)):
        sns.scatterplot(
            x=X_red[:, 0], y=X_red[:, 1],
            hue=y, palette='coolwarm',
            ax=axes[i], alpha=0.7, s=60
        )
        axes[i].set_title(title)
        axes[i].set_xlabel('Component 1')
        axes[i].set_ylabel('Component 2')
        axes[i].grid(True, linestyle='--', alpha=0.5)

    save_path = os.path.join(folder, "dim_reduction_comparison.png")
    plt.suptitle(f'Dimensionality Reduction Comparison {title_suffix}', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    plt.show()