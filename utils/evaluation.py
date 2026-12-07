
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def evaluate_synthetic_data(real_data, synthetic_data):
    """
    Gerçek ve sentetik veriyi temel istatistiksel ölçütlerle karşılaştırır.
    """

    numeric_columns = real_data.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = real_data.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    print("\n" + "=" * 55)
    print("SENTETİK VERİ KALİTE DEĞERLENDİRMESİ")
    print("=" * 55)

    # 1. Veri boyutları
    print("\n1. VERİ BOYUTLARI")
    print("Gerçek veri:", real_data.shape)
    print("Sentetik veri:", synthetic_data.shape)

    # 2. Eksik değer kontrolü
    print("\n2. EKSİK DEĞER KONTROLÜ")
    print("\nGerçek veri:")
    print(real_data.isnull().sum())

    print("\nSentetik veri:")
    print(synthetic_data.isnull().sum())

    # 3. Sayısal sütunların dağılım karşılaştırması
    print("\n3. SAYISAL DEĞİŞKENLER - KS TESTİ")

    ks_results = []

    for column in numeric_columns:
        statistic, p_value = ks_2samp(
            real_data[column].dropna(),
            synthetic_data[column].dropna()
        )

        ks_results.append({
            "column": column,
            "ks_statistic": statistic,
            "p_value": p_value
        })

    ks_df = pd.DataFrame(ks_results)
    print(ks_df.to_string(index=False))

    # 4. Kategorik değişken dağılımları
    print("\n4. KATEGORİK DEĞİŞKEN DAĞILIMLARI")

    for column in categorical_columns:
        real_distribution = (
            real_data[column].value_counts(normalize=True)
        )

        synthetic_distribution = (
            synthetic_data[column].value_counts(normalize=True)
        )

        comparison = pd.concat(
            [
                real_distribution.rename("Real"),
                synthetic_distribution.rename("Synthetic")
            ],
            axis=1
        ).fillna(0)

        print(f"\n{column}:")
        print(comparison)

    # 5. Sayısal değişkenlerin korelasyon karşılaştırması
    print("\n5. KORELASYON MATRİSİ FARKI")

    real_corr = real_data[numeric_columns].corr()
    synthetic_corr = synthetic_data[numeric_columns].corr()

    correlation_difference = (
        real_corr - synthetic_corr
    ).abs()

    print(correlation_difference.round(3))

    mean_corr_difference = correlation_difference.to_numpy()[
        np.triu_indices_from(correlation_difference, k=1)
    ].mean()

    print(
        "\nOrtalama mutlak korelasyon farkı:",
        round(mean_corr_difference, 4)
    )

    # 6. Değer aralıkları
    print("\n6. DEĞER ARALIĞI KONTROLÜ")

    for column in numeric_columns:
        real_min = real_data[column].min()
        real_max = real_data[column].max()

        synthetic_min = synthetic_data[column].min()
        synthetic_max = synthetic_data[column].max()

        within_range = (
            synthetic_min >= real_min
            and synthetic_max <= real_max
        )

        print(
            f"{column}: "
            f"Gerçek [{real_min:.2f}, {real_max:.2f}] | "
            f"Sentetik [{synthetic_min:.2f}, {synthetic_max:.2f}] | "
            f"Aralık içinde: {within_range}"
        )

    return {
        "ks_results": ks_df,
        "correlation_difference": correlation_difference,
        "mean_correlation_difference": mean_corr_difference
    }
