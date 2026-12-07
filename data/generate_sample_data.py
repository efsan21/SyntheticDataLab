
import numpy as np
import pandas as pd

# Sonuçların tekrar üretilebilir olması için
np.random.seed(42)

# Örnek veri sayısı
n = 1000

# Bölümler
departments = np.random.choice(
    ["Software Engineering", "Computer Engineering",
     "Electrical Engineering", "Industrial Engineering"],
    size=n
)

# Öğrenci özellikleri
age = np.random.randint(18, 30, size=n)

study_hours = np.random.normal(3.5, 1.5, size=n)
study_hours = np.clip(study_hours, 0.5, 10)

absences = np.random.poisson(4, size=n)
absences = np.clip(absences, 0, 20)

attendance_rate = 100 - absences * 3 + np.random.normal(0, 5, n)
attendance_rate = np.clip(attendance_rate, 40, 100)

# Sınav puanı: çalışma süresi ve katılım arttıkça
# genel olarak yükselir; devamsızlık arttıkça düşer.
exam_score = (
    35
    + study_hours * 5
    + attendance_rate * 0.25
    - absences * 1.2
    + np.random.normal(0, 8, n)
)

exam_score = np.clip(exam_score, 0, 100)

# DataFrame oluştur
df = pd.DataFrame({
    "age": age,
    "study_hours": np.round(study_hours, 2),
    "absences": absences,
    "attendance_rate": np.round(attendance_rate, 2),
    "exam_score": np.round(exam_score, 2),
    "department": departments
})

# CSV olarak kaydet
df.to_csv("data/raw/student_performance.csv", index=False)

print("Örnek veri seti oluşturuldu!")
print("Veri boyutu:", df.shape)
print("\nİlk 5 satır:")
print(df.head())
print("\nVeri tipleri:")
print(df.dtypes)
