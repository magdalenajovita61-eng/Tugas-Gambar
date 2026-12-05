"""
Tugas PSD - Ekstraksi fitur citra (warna + GLCM) dan klasifikasi Rapi vs Berantakan

Fitur (14 + label):
  mean_R, mean_G, mean_B, std_R, std_G, std_B, skew_R, skew_G, skew_B,
  energi, entropi, kontras, korelasi, homogenitas, label
Cara pakai:
  python ekstraksi_klasifikasi.py --data ./data        # folder berisi subfolder rapi/ dan berantakan/
"""
import argparse, glob, hashlib, os
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

UKURAN_MAX = 512   # semua gambar diperkecil supaya fitur sebanding & cepat
SEED = 42

def baca_gambar(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((UKURAN_MAX, UKURAN_MAX))
    return im

def fitur_warna(rgb):
    """mean, std, skewness tiap channel R,G,B"""
    a = np.asarray(rgb, dtype=np.float64)
    f = {}
    for i, c in enumerate("RGB"):
        ch = a[:, :, i].ravel()
        f[f"mean_{c}"] = ch.mean()
        f[f"std_{c}"] = ch.std()
        f[f"skew_{c}"] = skew(ch)
    return f

def fitur_glcm(rgb):
    """greyscale -> GLCM (jarak 1, sudut 0/45/90/135, dirata-rata) -> 5 fitur tekstur"""
    grey = np.array(rgb.convert("L"), dtype=np.uint8)
    glcm = graycomatrix(grey, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=256, symmetric=True, normed=True)
    p = glcm.mean(axis=(2, 3))                      # rata-rata semua sudut (256x256)
    nz = p[p > 0]
    return {
        "energi": graycoprops(glcm, "energy").mean(),
        "entropi": -np.sum(nz * np.log2(nz)),       # graycoprops tidak punya entropi -> hitung manual
        "kontras": graycoprops(glcm, "contrast").mean(),
        "korelasi": graycoprops(glcm, "correlation").mean(),
        "homogenitas": graycoprops(glcm, "homogeneity").mean(),
    }

def ekstraksi(data_dir):
    rows = []
    for label in ["rapi", "berantakan"]:
        for path in sorted(glob.glob(os.path.join(data_dir, label, "*"))):
            if not path.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            rgb = baca_gambar(path)
            r = {"nama_file": os.path.basename(path)}
            r.update(fitur_warna(rgb)); r.update(fitur_glcm(rgb))
            r["label"] = label
            r["_md5"] = hashlib.md5(open(path, "rb").read()).hexdigest()
            rows.append(r)
            print(f"[{len(rows):3d}] {label:10s} {os.path.basename(path)}")
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="./hasil")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = ekstraksi(a.data)
    df.drop(columns="_md5").to_csv(f"{a.out}/fitur_citra.csv", index=False)
    print("\nCSV tersimpan:", df.shape)

    # --- buang gambar duplikat persis (file sama diupload beda nama) agar tidak bocor train/test
    dedup = df.drop_duplicates("_md5").reset_index(drop=True)
    print(f"Duplikat dibuang untuk klasifikasi: {len(df)-len(dedup)} -> {len(dedup)} gambar")

    fitur = [c for c in dedup.columns if c not in ("nama_file", "label", "_md5")]
    X = dedup[fitur].to_numpy(dtype=float)
    y = np.array(dedup["label"].tolist())
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    model = {
        "KNN (k=5)": KNeighborsClassifier(5),
        "SVM (RBF)": SVC(kernel="rbf", C=1),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(200, random_state=SEED),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    hasil, cms = [], {}
    for nama, clf in model.items():
        pipe = make_pipeline(StandardScaler(), clf)
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        cvs = cross_val_score(make_pipeline(StandardScaler(), clf), X, y, cv=cv)
        hasil.append({"model": nama, "akurasi_test": accuracy_score(yte, pred),
                      "akurasi_cv5_mean": cvs.mean(), "akurasi_cv5_std": cvs.std()})
        cms[nama] = (confusion_matrix(yte, pred, labels=["rapi", "berantakan"]), pred)
    hs = pd.DataFrame(hasil).sort_values("akurasi_cv5_mean", ascending=False)
    hs.to_csv(f"{a.out}/perbandingan_model.csv", index=False)
    print("\n", hs.round(4).to_string(index=False))

    # --- confusion matrix semua model
    fig, axs = plt.subplots(1, len(cms), figsize=(4*len(cms), 4))
    for ax, (nama, (cm, _)) in zip(axs, cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=["rapi", "berantakan"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{nama}\nakurasi={accuracy_score(yte, cms[nama][1]):.2%}")
    plt.tight_layout(); plt.savefig(f"{a.out}/confusion_matrix.png", dpi=150)

    best = hs.iloc[0]["model"]
    print(f"\nModel terbaik (CV): {best}")
    print(classification_report(yte, cms[best][1], digits=3))
