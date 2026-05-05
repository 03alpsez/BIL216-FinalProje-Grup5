"""
classifier.py
-------------
SVM tabanlı duygu sınıflandırıcısı – Final Proje (Faz 1)
BIL216 – Grup 05 | 2025-2026 Bahar Dönemi

Özellikler : ~79 özellik (F0, ZCR, MFCC×26, ΔMFCC×26, Spectral×8, Chroma×12, RMS×2)
Algoritma  : StandardScaler + SVC (RBF)
CV         : StratifiedKFold(5) – LOO'dan 10x hızlı, benzer doğruluk
"""

import numpy as np
import pandas as pd
from sklearn.svm             import SVC
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from audio_analysis import (
    N_MFCC, mfcc_column_names, delta_mfcc_column_names,
    SPECTRAL_COLS, chroma_column_names
)

# ──────────────────────────────────────────────
# ETİKET HARİTALARI
# ──────────────────────────────────────────────

EMOTION_MAP = {
    "N": "Nötr",
    "M": "Mutlu",
    "O": "Öfkeli",
    "U": "Üzgün",
    "S": "Şaşkın",
}
EMOTION_MAP_INV = {v: k for k, v in EMOTION_MAP.items()}
EMOTION_COLORS  = {"N":"#6B7FA3","M":"#FFD166","O":"#FF6B6B","U":"#5B8EFF","S":"#00E5A0"}
EMOTION_ICONS   = {"N":"😐","M":"😊","O":"😠","U":"😢","S":"😲"}

# ──────────────────────────────────────────────
# ETİKET NORMALİZASYONU
# ──────────────────────────────────────────────

_NORM = {
    "nötr":"N","notr":"N","n":"N","neutral":"N","nötür":"N","nötrr":"N",
    "mutlu":"M","m":"M","happy":"M","neşeli":"M","neseli":"M",
    "öfkeli":"O","ofkeli":"O","o":"O","angry":"O","kızgın":"O","kizgin":"O","ofke":"O","öfke":"O",
    "üzgün":"U","uzgun":"U","u":"U","sad":"U","uzgün":"U",
    "şaşkın":"S","saskin":"S","saskın":"S","s":"S","surprised":"S","şaşırma":"S","şaşkin":"S",
}

def normalize_label(label):
    if not isinstance(label, str):
        label = str(label)
    return _NORM.get(label.strip().lower(), label.strip())

# ──────────────────────────────────────────────
# ÖZELLİK SÜTUNLARI (~79)
# ──────────────────────────────────────────────

BASE_FEATURES  = ["mean_f0","std_f0","mean_zcr","mean_energy","voiced_ratio","rms_mean","rms_std"]
MFCC_FEATURES  = mfcc_column_names(N_MFCC)       # 26
DELTA_FEATURES = delta_mfcc_column_names(N_MFCC)  # 26
CHROMA_FEATS   = chroma_column_names()             # 12
ALL_FEATURES   = BASE_FEATURES + MFCC_FEATURES + DELTA_FEATURES + SPECTRAL_COLS + CHROMA_FEATS


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    X = []
    for feat in ALL_FEATURES:
        col = df[feat].fillna(0).values if feat in df.columns else np.zeros(len(df))
        X.append(col)
    return np.column_stack(X)

# ──────────────────────────────────────────────
# TEK DOSYA FALLBACK
# ──────────────────────────────────────────────

def classify_single(mean_f0, std_f0, mean_zcr, mean_energy, mfcc_mean=None):
    if mean_f0 <= 0:
        return "N","Nötr"
    if mean_zcr < 0.06 and std_f0 < 25:
        return "U","Üzgün"
    if std_f0 > 55 and mean_f0 > 160:
        return "S","Şaşkın"
    if mean_zcr > 0.10 and std_f0 > 35:
        return "O","Öfkeli"
    if mean_f0 > 185 or (mean_zcr > 0.07 and std_f0 > 20):
        return "M","Mutlu"
    return "N","Nötr"

# ──────────────────────────────────────────────
# SVM + STRATİFİED K-FOLD CV
# ──────────────────────────────────────────────

# Grid: sadece en iyi 4 kombinasyon (hız için azaltıldı)
_PARAM_GRID = [
    {"C":1.0,   "gamma":"scale"},
    {"C":10.0,  "gamma":"scale"},
    {"C":100.0, "gamma":"scale"},
    {"C":10.0,  "gamma":"auto"},
]


def train_and_evaluate(results_df: pd.DataFrame, k=None, n_folds: int = 5):
    """
    SVM + StratifiedKFold CV ile eğitim ve değerlendirme.

    StratifiedKFold: LOO'dan ~10x hızlı, her sınıftan eşit örnek alır.

    Döndürür:
        accuracy, predictions, conf_matrix,
        final_model, scaler, valid_indices, best_params
    """
    labels = list(EMOTION_MAP.keys())
    df = results_df.dropna(subset=["Gercek_Duygu"]).copy()
    df = df[df["Gercek_Duygu"].isin(labels)]
    valid_indices = df.index.tolist()
    df = df.reset_index(drop=True)

    if len(df) < 2:
        preds = _rule_based_batch(df)
        acc, conf = evaluate(df["Gercek_Duygu"].tolist(), preds)
        return acc, preds, conf, None, None, valid_indices, {}

    X = build_feature_matrix(df)
    y = df["Gercek_Duygu"].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fold sayısını sınırla (her sınıftan en az 1 örnek gerekiyor)
    min_class = min(np.bincount([labels.index(l) for l in y if l in labels]))
    actual_folds = max(2, min(n_folds, min_class))
    cv = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=42)

    best_acc, best_preds, best_params = -1.0, [], _PARAM_GRID[0]

    for params in _PARAM_GRID:
        try:
            clf = SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], random_state=42)
            preds_cv = cross_val_predict(clf, X_scaled, y, cv=cv)
            acc_cv   = float(np.mean(preds_cv == y))
            if acc_cv > best_acc:
                best_acc    = acc_cv
                best_preds  = list(preds_cv)
                best_params = params
        except Exception:
            continue

    accuracy, conf = evaluate(y.tolist(), best_preds)

    # Final model: tüm veriye fit
    final_model = SVC(kernel="rbf", C=best_params["C"],
                      gamma=best_params["gamma"], random_state=42)
    final_model.fit(X_scaled, y)

    return accuracy, best_preds, conf, final_model, scaler, valid_indices, best_params


def predict_single_with_model(feats, model, scaler):
    if model is None or scaler is None:
        return classify_single(feats["mean_f0"], feats["std_f0"],
                               feats["mean_zcr"], feats["mean_energy"])
    row = {f: 0.0 for f in ALL_FEATURES}
    row.update({
        "mean_f0": feats["mean_f0"], "std_f0": feats["std_f0"],
        "mean_zcr": feats["mean_zcr"], "mean_energy": feats["mean_energy"],
        "voiced_ratio": feats.get("voiced_ratio", 0.0),
        "rms_mean": feats.get("rms_mean", 0.0),
        "rms_std":  feats.get("rms_std",  0.0),
    })
    for i, v in enumerate(feats.get("mfcc_mean",  [])):
        row[f"mfcc_mean_{i}"]  = float(v)
    for i, v in enumerate(feats.get("mfcc_std",   [])):
        row[f"mfcc_std_{i}"]   = float(v)
    for i, v in enumerate(feats.get("delta_mean", [])):
        row[f"delta_mean_{i}"] = float(v)
    for i, v in enumerate(feats.get("delta_std",  [])):
        row[f"delta_std_{i}"]  = float(v)
    for col in SPECTRAL_COLS:
        row[col] = feats.get(col, 0.0)
    for i, v in enumerate(feats.get("chroma_mean", np.zeros(12))):
        row[f"chroma_{i}"] = float(v)
    X        = np.array([[row[f] for f in ALL_FEATURES]])
    X_scaled = scaler.transform(X)
    code     = model.predict(X_scaled)[0]
    return code, EMOTION_MAP.get(code, "?")


def evaluate(true_labels, predictions):
    labels      = list(EMOTION_MAP.keys())
    conf_matrix = {t: {p: 0 for p in labels} for t in labels}
    correct = total = 0
    for true, pred in zip(true_labels, predictions):
        if true in labels and pred in labels:
            conf_matrix[true][pred] += 1
            if true == pred:
                correct += 1
            total += 1
    return (correct / total if total > 0 else 0.0), conf_matrix


def _rule_based_batch(df):
    return [classify_single(r.get("mean_f0",0), r.get("std_f0",0),
                             r.get("mean_zcr",0), r.get("mean_energy",0))[0]
            for _, r in df.iterrows()]
