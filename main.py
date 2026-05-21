import numpy as np
import pandas as pd
from data_processor import DataProcessor
from clustering_kmeans_em import run_kmeans, run_em, visualize_clustering, plot_elbow_and_silhouette
from model_neural_network import  train_nn_with_cv
from reduce_dimension import run_pca, run_ica, run_rp, visualize_dim_reduction
import matplotlib.pyplot as plt
import seaborn as sns


if __name__ == "__main__":
# data processing
    processor = DataProcessor('heart.csv')
    processor.load_and_clean_data()
    X, y = processor.preprocess_data()

# 一、Only Clustering
    # 1. find best k
    best_k, best_score = plot_elbow_and_silhouette(processor.X_scaled, max_k=10)
    print(f"best k = {best_k}，silhouette = {best_score:.4f}")

    # 2. correlations
    correlations = processor.df.corr()['target'].abs().sort_values(ascending=False)
    top_features = correlations.drop('target').head(2).index.tolist()
    print(f"\n[correlations] the most influential features: {top_features}")

    # 3. using best k to run clustering
      # K-Means
    km_labels, km_sil, _ = run_kmeans(processor.X_scaled, n_clusters=best_k)
    visualize_clustering(processor.df, km_labels, top_features,
                         f'K-Means Clustering (k={best_k})', 'kmeans_result.png')
      # EM
    em_labels, em_sil, _ = run_em(processor.X_scaled, n_components=best_k)
    visualize_clustering(processor.df, em_labels, top_features,
                         f'EM Clustering (k={best_k})', 'em_result.png')

# 二、Only Reducing Dimensions
    target_components = 2  # 设置降维后的目标维度
    # 1. run PCA
    X_pca, pca_model = run_pca(processor.X_scaled, n_components=target_components)

    # 2.run ICA
    X_ica, ica_model = run_ica(processor.X_scaled, n_components=target_components)

    # 3. run rp
    X_rp, rp_model = run_rp(processor.X_scaled, n_components=target_components)

    # visualization
    visualize_dim_reduction(processor.X_scaled, y, "(Colored by Heart Disease Target)")

#   三、Combinations
    all_results = []
    # --- PCA Combinations ---

    # PCA + K-Means
    label_pca_km, score_pca_km, _ = run_kmeans(X_pca, n_clusters=best_k)
    all_results.append(["PCA + K-Means", score_pca_km])

    # PCA + EM
    label_pca_em, score_pca_em, _ = run_em(X_pca, n_components=best_k)
    all_results.append(["PCA + EM", score_pca_em])

    # --- ICA Combinations ---
    # ICA + K-Means
    label_ica_km, score_ica_km, _ = run_kmeans(X_ica, n_clusters=best_k)
    all_results.append(["ICA + K-Means", score_ica_km])

    # ICA + EM
    label_ica_em, score_ica_em, _ = run_em(X_ica, n_components=best_k)
    all_results.append(["ICA + EM", score_ica_em])

    # --- RP Combinations ---
    # RP + K-Means
    label_rp_km, score_rp_km, _ = run_kmeans(X_rp, n_clusters=best_k)
    all_results.append(["RP + K-Means", score_rp_km])

    # RP + EM
    label_rp_em, score_rp_em, _ = run_em(X_rp, n_components=best_k)
    all_results.append(["RP + EM", score_rp_em])

    # transfer to DataFrame
    results_df = pd.DataFrame(all_results, columns=["Combination (Method + Cluster)", "Silhouette Score"])

    print("\n" + "=" * 50)
    print("  Dimensionality Reduction + Clustering Results  ")
    print("=" * 50)

    print(results_df.to_string(index=False, formatters={'Silhouette Score': '{:,.4f}'.format}))

    best_row = results_df.loc[results_df["Silhouette Score"].idxmax()]

    print("-" * 50)
    print(f"Conclusion: The best combination is [{best_row['Combination (Method + Cluster)']}]")
    print(f"Highest Silhouette Score: {best_row['Silhouette Score']:.4f}")
    print("-" * 50)
    # 绘图 6 种组合的聚类结果
    plot_map = {
        "PCA": (X_pca, {"K-Means": label_pca_km, "EM": label_pca_em}),
        "ICA": (X_ica, {"K-Means": label_ica_km, "EM": label_ica_em}),
        "RP": (X_rp, {"K-Means": label_rp_km, "EM": label_rp_em})
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Clustering Results Comparison (DR + Clustering Combinations)', fontsize=16)

    # 遍历降维方法和聚类方法进行绘图
    for col, (dr_name, (data, clusters)) in enumerate(plot_map.items()):
        for row, (cl_name, labels) in enumerate(clusters.items()):
            ax = axes[row, col]

            # 使用 Seaborn 绘制散点图
            sns.scatterplot(
                x=data[:, 0], y=data[:, 1],
                hue=labels, palette='viridis',
                ax=ax, legend='full', alpha=0.8
            )

            # 设置标题和标签
            ax.set_title(f"{dr_name} + {cl_name}", fontsize=12)
            if row == 1: ax.set_xlabel(f"{dr_name} Component 1")
            if col == 0: ax.set_ylabel(f"{cl_name} Labels")
            ax.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # 保存结果
    save_path = '/Users/lvlu/PycharmProjects/HeartDisease_Unsupervised/result/dr_clustering_6_combinations.png'
    plt.savefig(save_path)
    plt.show()
    
# 四、Use the three-dimensional reduced data for training the NN model
    nn_comparison_results = []

    # 1. PCA + NN
    acc_pca, auc_pca = train_nn_with_cv(
        X_pca, y,
        title='ROC Curve - PCA + NN',
        save_filename='roc_pca_nn.png'
    )
    nn_comparison_results.append(["PCA + NN", acc_pca, auc_pca])

    # 2. ICA + NN
    acc_ica, auc_ica = train_nn_with_cv(
        X_ica, y,
        title='ROC Curve - ICA + NN',
        save_filename='roc_ica_nn.png'
    )
    nn_comparison_results.append(["ICA + NN", acc_ica, auc_ica])

    # 3. RP + NN
    acc_rp, auc_rp = train_nn_with_cv(
        X_rp, y,
        title='ROC Curve - RP + NN',
        save_filename='roc_rp_nn.png'
    )
    nn_comparison_results.append(["RP + NN", acc_rp, auc_rp])

    # --- 4. 输出最终对比表格 ---
    nn_df = pd.DataFrame(nn_comparison_results, columns=["Method", "Avg Accuracy", "Avg AUC"])

    print("\n" + "-" * 50)
    print(nn_df.to_string(index=False, formatters={
        'Avg Accuracy': '{:.2%}'.format,
        'Avg AUC': '{:.4f}'.format
    }))

    # 找到表现最好降维特征
    best_nn = nn_df.loc[nn_df["Avg AUC"].idxmax()]
    print("-" * 50)
    print(f"Conclusion: NN performs best on [{best_nn['Method']}] features.")
    print(f"Final Mean AUC: {best_nn['Avg AUC']:.4f}")
    print("-" * 50)


# 五、将聚类结果作为新特征加入原数据集并进行nn预测

    # 数据准备：将两种聚类的结果加入原数据集
    X_with_clusters = X.copy()
    X_with_clusters['KMeans_Label'] = km_labels
    X_with_clusters['EM_Label'] = em_labels
        # 以 DataFrame 完整表格形式展示
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(X_with_clusters.head())

    # 比较新数据集下的NN表现 (包括5折交叉验证)
    cluster_feature_results = []
        # 准备特征集：原始标准化数据 + 聚类标签（分别使用km和em的那一列）
    X_scaled_km = np.column_stack((processor.X_scaled, km_labels))
    X_scaled_em = np.column_stack((processor.X_scaled, em_labels))

        # 开始使用NN模型进行预测（使用带km特征的数据）
    acc_km_feat, auc_km_feat = train_nn_with_cv(
        X_scaled_km, y,
        title='ROC Curve - Original + KMeans Feature',
        save_filename='roc_combined_km.png'
    )
    cluster_feature_results.append(["Original + KMeans", acc_km_feat, auc_km_feat])
        # 开始使用NN模型进行预测（使用带em特征的数据）
    acc_em_feat, auc_em_feat = train_nn_with_cv(
        X_scaled_em, y,
        title='ROC Curve - Original + EM Feature',
        save_filename='roc_combined_em.png'
    )
    cluster_feature_results.append(["Original + EM", acc_em_feat, auc_em_feat])

         # 输出对比表格
    cluster_feat_df = pd.DataFrame(cluster_feature_results, columns=["Feature Set", "Avg Accuracy", "Avg AUC"])
    print("NEW: Comparison of Clustering Labels as Features")
    print(cluster_feat_df.to_string(index=False, formatters={
        'Avg Accuracy': '{:.2%}'.format,
        'Avg AUC': '{:.4f}'.format
    }))
