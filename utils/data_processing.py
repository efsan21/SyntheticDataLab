
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class TabularDataProcessor:
    """
    Tabular veriyi VAE ve Diffusion modellerinin
    kullanabileceği sayısal matrise dönüştürür.
    """

    def __init__(self):
        self.numeric_columns = []
        self.categorical_columns = []
        self.category_values = {}
        self.scaler = MinMaxScaler()
        self.feature_names = []
        self.is_fitted = False

    def fit(self, df):
        """Dönüştürme kurallarını eğitim verisinden öğrenir."""

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Girdi bir pandas DataFrame olmalıdır.")

        if df.empty:
            raise ValueError("Veri seti boş olamaz.")

        if df.isnull().any().any():
            raise ValueError("Veri setinde eksik değerler var.")

        self.numeric_columns = df.select_dtypes(
            include=["number"]
        ).columns.tolist()

        self.categorical_columns = df.select_dtypes(
            exclude=["number"]
        ).columns.tolist()

        if not self.numeric_columns and not self.categorical_columns:
            raise ValueError("İşlenebilecek sütun bulunamadı.")

        if self.numeric_columns:
            self.scaler.fit(df[self.numeric_columns])

        self.category_values = {}

        for column in self.categorical_columns:
            self.category_values[column] = sorted(
                df[column].astype(str).unique().tolist()
            )

        self.feature_names = list(self.numeric_columns)

        for column in self.categorical_columns:
            for category in self.category_values[column]:
                self.feature_names.append(
                    f"{column}={category}"
                )

        self.is_fitted = True
        return self

    def transform(self, df):
        """Veriyi ölçeklendirir ve kategorik sütunları one-hot kodlar."""

        if not self.is_fitted:
            raise RuntimeError("Önce fit() çalıştırılmalıdır.")

        if df.isnull().any().any():
            raise ValueError("Veri setinde eksik değerler var.")

        parts = []

        if self.numeric_columns:
            numeric_data = self.scaler.transform(
                df[self.numeric_columns]
            )
            parts.append(numeric_data)

        for column in self.categorical_columns:
            categories = self.category_values[column]
            values = df[column].astype(str)

            unknown = set(values.unique()) - set(categories)

            if unknown:
                raise ValueError(
                    f"{column} sütununda bilinmeyen kategoriler: {unknown}"
                )

            one_hot = np.zeros(
                (len(df), len(categories)),
                dtype=np.float32
            )

            category_to_index = {
                category: index
                for index, category in enumerate(categories)
            }

            for row_index, value in enumerate(values):
                one_hot[
                    row_index,
                    category_to_index[value]
                ] = 1.0

            parts.append(one_hot)

        return np.concatenate(parts, axis=1).astype(np.float32)

    def inverse_transform(self, data):
        """Modelin ürettiği sayısal matrisi tabloya dönüştürür."""

        if not self.is_fitted:
            raise RuntimeError("Önce fit() çalıştırılmalıdır.")

        data = np.asarray(data)

        expected_features = len(self.feature_names)

        if data.ndim != 2 or data.shape[1] != expected_features:
            raise ValueError(
                f"Beklenen veri boyutu: (satır sayısı, {expected_features})"
            )

        result = {}
        position = 0

        if self.numeric_columns:
            numeric_count = len(self.numeric_columns)

            numeric_data = data[
                :, position:position + numeric_count
            ]

            numeric_data = self.scaler.inverse_transform(
                numeric_data
            )

            for index, column in enumerate(self.numeric_columns):
                result[column] = numeric_data[:, index]

            position += numeric_count

        for column in self.categorical_columns:
            categories = self.category_values[column]
            category_count = len(categories)

            category_data = data[
                :, position:position + category_count
            ]

            selected_indices = np.argmax(
                category_data, axis=1
            )

            result[column] = [
                categories[index]
                for index in selected_indices
            ]

            position += category_count

        return pd.DataFrame(result)
