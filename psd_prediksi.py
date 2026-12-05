# ============================================================
# PSD - Prediksi gambar baru (rapi / berantakan)
# Jalankan SETELAH psd_ekstraksi_gambar.py (model sudah tersimpan)
#
#   python psd_prediksi.py              -> dialog pilih gambar
#   python psd_prediksi.py foto.jpg     -> langsung prediksi
# ============================================================
import sys
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import fitur as F

MODEL_PATH = "model_terbaik.joblib"
AMBANG_YAKIN = 0.60  # di bawah ini dianggap "tidak yakin"


def pilih_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Pilih gambar",
        filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")],
    )
    root.destroy()
    return path


def prediksi(path, bundle):
    hasil = F.baca_gambar(path)
    if hasil is None:
        raise ValueError(f"Gambar tidak bisa dibaca: {path}")
    rgb, gray = hasil
    wajib, tambahan = F.ekstrak_semua(rgb, gray)
    X = pd.DataFrame([{**wajib, **tambahan}])[bundle["features"]]
    X_s = bundle["scaler"].transform(X)

    model = bundle["model"]
    label = model.predict(X_s)[0]
    proba = dict(zip(model.classes_, model.predict_proba(X_s)[0]))
    return rgb, label, proba


if __name__ == "__main__":
    bundle = joblib.load(MODEL_PATH)
    path = sys.argv[1] if len(sys.argv) > 1 else pilih_file()
    if not path:
        sys.exit("Tidak ada gambar dipilih.")

    rgb, label, proba = prediksi(path, bundle)
    yakin = proba[label]
    detail = " | ".join(f"{k}: {v * 100:.1f}%" for k, v in proba.items())

    if yakin < AMBANG_YAKIN:
        judul = f"Tidak yakin (cenderung {label})\n{detail}"
    else:
        judul = f"Prediksi: {label}\n{detail}"
    print(f"Model: {bundle['nama_model']}\n{judul}")

    plt.imshow(rgb)
    plt.title(judul)
    plt.axis("off")
    plt.show()
