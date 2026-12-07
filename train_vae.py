
import pandas as pd
from sklearn.model_selection import train_test_split

from models.vae_model import TabularVAE


# 1. Veriyi yükle
df = pd.read_csv("data/raw/student_performance.csv")

# 2. Eğitim ve test verilerine ayır
train_data, test_data = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

print("Eğitim verisi:", train_data.shape)
print("Test verisi:", test_data.shape)

# 3. VAE modelini oluştur
vae = TabularVAE(
    epochs=100,
    batch_size=128
)

# 4. Modeli eğit
print("\nVAE eğitimi başlıyor...")
vae.fit(train_data)

print("\nVAE eğitimi tamamlandı!")

# 5. Sentetik veri üret
synthetic_data = vae.sample(num_rows=200)

# 6. Sonuçları kaydet
synthetic_data.to_csv(
    "data/synthetic/vae_synthetic.csv",
    index=False
)

print("\nSentetik veri üretildi!")
print("Üretilen veri boyutu:", synthetic_data.shape)

print("\nSentetik verinin ilk 5 satırı:")
print(synthetic_data.head())

print("\nSütun bilgileri:")
print(synthetic_data.dtypes)

print("\nDosya kaydedildi:")
print("data/synthetic/vae_synthetic.csv")
