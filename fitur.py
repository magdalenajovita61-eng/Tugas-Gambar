# ============================================================
# fitur.py - semua fungsi ekstraksi fitur (dipakai oleh script
# latih DAN script prediksi supaya fiturnya pasti sama)
# ============================================================
import numpy as np
import cv2
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG_SIZE = (256, 256)
GRID = 3  # grid GRID x GRID untuk fitur per blok


# ---------------- FITUR WAJIB ----------------
def fitur_warna(img_rgb):
    f = {}
    for i, ch in enumerate(["R", "G", "B"]):
        data = img_rgb[:, :, i].astype(np.float64).ravel()
        f[f"mean_{ch}"] = data.mean()
        f[f"std_{ch}"] = data.std()
        f[f"skew_{ch}"] = skew(data)
    return f


def _glcm_props(gray, distances, levels=256):
    glcm = graycomatrix(
        gray, distances=distances,
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=levels, symmetric=True, normed=True,
    )
    return glcm


def _entropy(glcm, d_idx=0):
    eps = 1e-12
    return float(np.mean([
        -np.sum(glcm[:, :, d_idx, a] * np.log2(glcm[:, :, d_idx, a] + eps))
        for a in range(glcm.shape[3])
    ]))


def fitur_glcm(gray):
    glcm = _glcm_props(gray, [1])
    return {
        "energi": graycoprops(glcm, "energy").mean(),
        "entropy": _entropy(glcm),
        "kontras": graycoprops(glcm, "contrast").mean(),
        "korelasi": graycoprops(glcm, "correlation").mean(),
        "homogenitas": graycoprops(glcm, "homogeneity").mean(),
    }


def fitur_wajib(rgb, gray):
    return {**fitur_warna(rgb), **fitur_glcm(gray)}


# ---------------- FITUR TAMBAHAN ----------------
def fitur_glcm_multi(gray):
    """GLCM jarak jauh (3 dan 5 px) -> tekstur skala lebih besar."""
    g = (gray // 8).astype(np.uint8)  # 32 level biar cepat
    glcm = _glcm_props(g, [3, 5], levels=32)
    f = {}
    for i, d in enumerate([3, 5]):
        f[f"kontras_d{d}"] = graycoprops(glcm, "contrast")[i].mean()
        f[f"homogen_d{d}"] = graycoprops(glcm, "homogeneity")[i].mean()
        f[f"entropy_d{d}"] = _entropy(glcm, i)
    return f


def fitur_tepi(gray):
    """Kepadatan tepi + ketajaman (Laplacian) + histogram arah gradien."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 80, 160)
    f = {
        "edge_density": edges.mean() / 255.0,
        "laplacian_var": cv2.Laplacian(gray, cv2.CV_64F).var(),
    }

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.arctan2(gy, gx) % np.pi)  # 0..pi
    hist, _ = np.histogram(ang, bins=8, range=(0, np.pi), weights=mag)
    hist = hist / (hist.sum() + 1e-12)
    for i, h in enumerate(hist):
        f[f"grad_ori_{i}"] = h
    # entropi arah: tinggi = arah tepi acak (berantakan), rendah = teratur
    f["grad_ori_entropy"] = float(-np.sum(hist * np.log2(hist + 1e-12)))
    f["grad_mag_mean"] = mag.mean()
    return f


def fitur_lbp(gray):
    """Histogram Local Binary Pattern (tekstur lokal), 10 bin."""
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10))
    hist = hist / (hist.sum() + 1e-12)
    return {f"lbp_{i}": h for i, h in enumerate(hist)}


def fitur_blok(gray):
    """
    Bagi gambar jadi grid GRID x GRID, hitung statistik tiap blok,
    lalu ringkas VARIASI antar blok. Gambar rapi cenderung seragam
    antar blok, gambar berantakan bervariasi.
    """
    h, w = gray.shape
    bh, bw = h // GRID, w // GRID
    means, stds, edens, contrasts = [], [], [], []
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 80, 160)
    for i in range(GRID):
        for j in range(GRID):
            blk = gray[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
            e = edges[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
            means.append(blk.mean())
            stds.append(blk.std())
            edens.append(e.mean() / 255.0)
            g32 = (blk // 8).astype(np.uint8)
            gl = graycomatrix(g32, [1], [0, np.pi / 2], levels=32,
                              symmetric=True, normed=True)
            contrasts.append(graycoprops(gl, "contrast").mean())
    return {
        "blok_mean_std": np.std(means),
        "blok_std_mean": np.mean(stds),
        "blok_std_std": np.std(stds),
        "blok_edge_std": np.std(edens),
        "blok_edge_max": np.max(edens),
        "blok_kontras_std": np.std(contrasts),
        "blok_kontras_max": np.max(contrasts),
    }


def fitur_tambahan(rgb, gray):
    return {
        **fitur_glcm_multi(gray),
        **fitur_tepi(gray),
        **fitur_lbp(gray),
        **fitur_blok(gray),
    }


# ---------------- PEMBACA GAMBAR ----------------
def baca_gambar(path):
    """Baca gambar -> (rgb, gray) sudah di-resize. None jika gagal."""
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    bgr = cv2.resize(bgr, IMG_SIZE)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return rgb, gray


def ekstrak_semua(rgb, gray):
    """Return (fitur_wajib, fitur_tambahan) sebagai dict."""
    return fitur_wajib(rgb, gray), fitur_tambahan(rgb, gray)
