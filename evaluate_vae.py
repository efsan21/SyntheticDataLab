
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.evaluation import evaluate_synthetic_data

print("Değerlendirme başlatılıyor...")

# Orijinal veri setini yükle
df = pd.read_csv("data/raw/student_performance.csv")

# Eğitim ve test verisini ayır
train_data, test_data = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

print("Test verisi:", test_data.shape)

# Sentetik veriyi yükle
synthetic_data = pd.read_csv(
    "data/synthetic/vae_synthetic.csv"
)

print("Sentetik veri:", synthetic_data.shape)

# Değerlendirme fonksiyonunu çalıştır
results = evaluate_synthetic_data(
    real_data=test_data,
    synthetic_data=synthetic_data
)

print("\nDeğerlendirme tamamlandı!")
