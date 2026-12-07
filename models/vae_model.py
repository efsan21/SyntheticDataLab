
import os
import pandas as pd

from sdv.metadata import Metadata
from sdv.single_table import TVAESynthesizer


class TabularVAE:

    def __init__(self, epochs=100, batch_size=128):
        self.epochs = epochs
        self.batch_size = batch_size
        self.metadata = None
        self.synthesizer = None
        self.is_trained = False
        self.table_name = "students"

    def fit(self, data):

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Veri pandas DataFrame olmalıdır.")

        if data.empty:
            raise ValueError("Eğitim verisi boş olamaz.")

        if data.isnull().any().any():
            raise ValueError("Eğitim verisinde eksik değer var.")

        # Veri yapısına uygun metadata oluştur
        self.metadata = Metadata.detect_from_dataframes(
            data={self.table_name: data},
            infer_keys=None
        )

        # Önceki metadata dosyası varsa sil
        metadata_path = "outputs/vae_metadata.json"

        if os.path.exists(metadata_path):
            os.remove(metadata_path)

        self.metadata.save_to_json(metadata_path)

        # TVAE modelini oluştur
        self.synthesizer = TVAESynthesizer(
            metadata=self.metadata,
            epochs=self.epochs,
            batch_size=self.batch_size,
            enforce_min_max_values=True,
            enforce_rounding=True,
            enable_gpu=False
        )

        # Modeli eğit
        self.synthesizer.fit(
            data={self.table_name: data}
        )

        self.is_trained = True

        return self

    def sample(self, num_rows=100):

        if not self.is_trained:
            raise RuntimeError("Önce model eğitilmelidir.")

        if num_rows <= 0:
            raise ValueError(
                "Üretilecek satır sayısı pozitif olmalıdır."
            )

        generated = self.synthesizer.sample(
            num_rows=num_rows
        )

        if isinstance(generated, dict):
            return generated[self.table_name]

        return generated
