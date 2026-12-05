# ============================================================
# PSD - Ekstraksi Fitur Gambar & Klasifikasi (rapi vs berantakan)
# Butuh file fitur.py di folder yang sama.
# Struktur dataset:  DATASET_DIR/<nama_kelas>/gambar.jpg
# ============================================================
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import fitur as F

# ---------------- KONFIGURASI ----------------
DATASET_DIR = "datasets"
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SEED = 42

# ---------------- EKSTRAKSI ----------------
kelas_list = sorted(
    d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))
)
print("Kelas ditemukan:", kelas_list)

rows = []
cols_wajib, cols_tambahan = None, None
for label in kelas_list:
    folder = os.path.join(DATASET_DIR, label)
    files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(VALID_EXT)]
    print(f"Memproses {label}: {len(files)} gambar")
    for fname in files:
        hasil = F.baca_gambar(os.path.join(folder, fname))
        if hasil is None:
            print("  gagal baca:", fname)
            continue
        wajib, tambahan = F.ekstrak_semua(*hasil)
        if cols_wajib is None:
            cols_wajib, cols_tambahan = list(wajib), list(tambahan)
        rows.append({"filename": fname, **wajib, **tambahan, "label": label})

df_all = pd.DataFrame(rows)

# CSV sesuai tugas (14 fitur + label), CSV warna saja, dan CSV lengkap
df_all[["filename"] + cols_wajib + ["label"]].to_csv("fitur_lengkap.csv", index=False)
kolom_warna = [c for c in cols_wajib if c.split("_")[0] in ("mean", "std", "skew")]
df_all[["filename"] + kolom_warna + ["label"]].to_csv("fitur_warna.csv", index=False)
df_all.to_csv("fitur_extended.csv", index=False)

print("\nJumlah data per kelas:")
print(df_all.label.value_counts())
print(f"\nFitur wajib: {len(cols_wajib)} | Fitur tambahan: {len(cols_tambahan)}")


# ---------------- MODEL ----------------
def buat_model():
    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", C=3, class_weight="balanced", probability=True,
                   random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=2000,
                                                   class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300,
                                                class_weight="balanced",
                                                random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300,
                                            class_weight="balanced",
                                            random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced",
                                                random_state=SEED),
        "Naive Bayes": GaussianNB(),
    }


# ---------------- CROSS-VALIDATION: BASELINE vs EXTENDED ----------------
y = df_all["label"]
n_splits = max(2, min(5, y.value_counts().min()))
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

skor = {}
for nama_set, cols in [("Baseline (14 fitur)", cols_wajib),
                       ("Extended (semua fitur)", cols_wajib + cols_tambahan)]:
    for nama, model in buat_model().items():
        pipe = make_pipeline(StandardScaler(), model)
        cv = cross_val_score(pipe, df_all[cols], y, cv=skf, scoring="accuracy")
        skor[(nama_set, nama)] = cv.mean()

tabel = pd.Series(skor).unstack(0).round(4)
print(f"\n=== Akurasi cross-validation ({n_splits}-fold) ===")
print(tabel)
tabel.to_csv("perbandingan_akurasi_cv.csv")

# ---------------- MODEL FINAL (fitur extended, model terbaik CV) ----------------
cols_final = cols_wajib + cols_tambahan
nama_terbaik = tabel["Extended (semua fitur)"].idxmax()
print(f"\nModel terbaik (CV): {nama_terbaik}")

X = df_all[cols_final]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

model_final = None
for nama, model in buat_model().items():
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, pred)
    print(f"\n===== {nama} (test acc={acc:.4f}) =====")
    print(classification_report(y_test, pred, zero_division=0))

    cm = confusion_matrix(y_test, pred, labels=kelas_list)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=kelas_list, yticklabels=kelas_list)
    plt.title(f"Confusion Matrix - {nama} (acc={acc:.3f})")
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.tight_layout()
    plt.savefig(f"cm_{nama.replace(' ', '_')}.png", dpi=120)
    plt.close()
    if nama == nama_terbaik:
        model_final = model

# ---------------- SIMPAN MODEL ----------------
joblib.dump(
    {"model": model_final, "scaler": scaler, "features": cols_final,
     "nama_model": nama_terbaik},
    "model_terbaik.joblib",
)
print(f"\nModel tersimpan: model_terbaik.joblib ({nama_terbaik})")
