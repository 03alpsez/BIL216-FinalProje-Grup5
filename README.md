# Konuşmadan Duygu Tanıma – Faz 1 (SVM)

Duygu tanıma projesinin ilk fazı: ~79 akustik özellik (F0, ZCR, MFCC, ΔMFCC, spektral, chroma, RMS) ve RBF çekirdekli SVM ile 5 duygu sınıflandırması, Streamlit arayüzü. Bu fazda doğruluk %65.3 oldu.

> **Projenin son hâli:** [BIL216-DonemSonuFinalProje-Grup5](https://github.com/03alpsez/BIL216-DonemSonuFinalProje-Grup5) (4 modelli ensemble, %72.3)

BIL216 Sinyaller ve Sistemler · Grup 05 · 2025-2026 Bahar

## Çalıştırma

```bash
python -m venv venv
# Windows: venv\Scripts\activate   |   Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Teknolojiler

Python · Streamlit · librosa · scikit-learn · NumPy · pandas · Matplotlib
