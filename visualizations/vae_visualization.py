
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs/plots", exist_ok=True)

from sklearn.model_selection import train_test_split

df = pd.read_csv("data/raw/student_performance.csv")

train_data, test_data = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

real = test_data.copy()

synthetic = pd.read_csv(
    "data/synthetic/vae_synthetic.csv"
)

# Sayısal değişkenlerin dağılımları
numeric_columns = [
    "age",
    "study_hours",
    "absences",
    "attendance_rate",
    "exam_score"
]

for column in numeric_columns:
    plt.figure(figsize=(8, 5))

    sns.histplot(
        real[column],
        color="blue",
        label="Gerçek Veri",
        stat="density",
        kde=True,
        alpha=0.4
    )

    sns.histplot(
        synthetic[column],
        color="orange",
        label="Sentetik Veri",
        stat="density",
        kde=True,
        alpha=0.4
    )

    plt.title(f"{column}: Gerçek ve Sentetik Veri")
    plt.xlabel(column)
    plt.ylabel("Yoğunluk")
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"outputs/plots/{column}.png")
    plt.close()

# Bölüm dağılımları
plt.figure(figsize=(9, 5))

department_comparison = pd.concat([
    real["department"].value_counts(normalize=True).rename("Gerçek"),
    synthetic["department"].value_counts(normalize=True).rename("Sentetik")
], axis=1).fillna(0)

department_comparison.plot(kind="bar")

plt.title("Bölüm Dağılımları")
plt.ylabel("Oran")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("outputs/plots/department.png")
plt.close()

# Korelasyon matrisleri
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(
    real[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm",
    ax=axes[0]
)

axes[0].set_title("Gerçek Veri Korelasyonu")

sns.heatmap(
    synthetic[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm",
    ax=axes[1]
)

axes[1].set_title("Sentetik Veri Korelasyonu")

plt.tight_layout()
plt.savefig("outputs/plots/correlation_comparison.png")
plt.close()

print("Grafikler başarıyla oluşturuldu!")
print("Kayıt klasörü: outputs/plots/")
