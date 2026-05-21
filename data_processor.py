import pandas as pd
from sklearn.preprocessing import StandardScaler


class DataProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.scaler = StandardScaler()

    def load_and_clean_data(self):
        try:
            self.df = pd.read_csv(self.file_path)
        except FileNotFoundError:
            print(f"Error: File {self.file_path} not found.")
            return

        self.df = self.df.dropna().drop_duplicates(keep='first')
        self.df = self.df[self.df['age'] >= 60].copy()
        self.df.reset_index(drop=True, inplace=True)
        print(f"dataset: {self.df.shape[0]}")

    def preprocess_data(self):
        if self.df is None:
            raise ValueError("Data not loaded.")

        #  One-Hot
        columns_to_encode = ['cp', 'restecg', 'slope', 'thal']
        df_encoded = pd.get_dummies(self.df, columns=columns_to_encode)

        # 提取特征 X 和 标签 y
        X = df_encoded.drop('target', axis=1)
        y = df_encoded['target']

        # 全量数据标准化 (供聚类使用)
        self.X_scaled = self.scaler.fit_transform(X)

        return X, y