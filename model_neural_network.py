import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, auc
import os


class MLP(nn.Module):

    def __init__(self, input_dim, hidden_layers=[32, 16], dropout_rate=0.2):
        super(MLP, self).__init__()
        layers = []
        prev = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev = h
        layers.append(nn.Linear(prev, 1))  # 输出层
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_nn_with_cv(X, y, hidden_layers=[32, 16], epochs=100, n_splits=5, title='ROC Curve', save_filename=None):

    if hasattr(X, 'values'): X = X.values
    if hasattr(y, 'values'): y = y.values

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    tprs, aucs, accuracies = [], [], []
    mean_fpr = np.linspace(0, 1, 100)

    plt.figure(figsize=(8, 6))

    for i, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # 转换为张量
        X_train_t = torch.FloatTensor(X_train)
        y_train_t = torch.FloatTensor(y_train).view(-1, 1)
        X_test_t = torch.FloatTensor(X_test)
        y_test_t = torch.FloatTensor(y_test).view(-1, 1)

        # 初始化模型
        model = MLP(input_dim=X.shape[1], hidden_layers=hidden_layers)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.01)

        # 训练
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss = criterion(model(X_train_t), y_train_t)
            loss.backward()
            optimizer.step()

        # 评估
        model.eval()
        with torch.no_grad():
            test_probs = torch.sigmoid(model(X_test_t)).numpy()
            test_preds = (test_probs > 0.5).astype(float)

            accuracies.append(accuracy_score(y_test, test_preds))
            fpr, tpr, _ = roc_curve(y_test, test_probs)
            roc_auc = auc(fpr, tpr)
            aucs.append(roc_auc)

            tprs.append(np.interp(mean_fpr, fpr, tpr))
            plt.plot(fpr, tpr, lw=1, alpha=0.3, label=f'Fold {i + 1} (AUC = {roc_auc:.2f})')

    # 绘制平均 ROC
    mean_tpr = np.mean(tprs, axis=0)
    mean_auc = auc(mean_fpr, mean_tpr)
    plt.plot(mean_fpr, mean_tpr, color='b', label=f'Mean ROC (AUC = {mean_auc:.2f})', lw=2)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('False Positive Rate');
    plt.ylabel('True Positive Rate')
    plt.title(title);
    plt.legend(loc="lower right")

    if save_filename: plt.savefig(f"result/{save_filename}")
    plt.close()

    return np.mean(accuracies), mean_auc