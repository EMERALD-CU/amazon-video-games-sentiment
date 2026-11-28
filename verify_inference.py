"""Verifikasi inferensi dari file .joblib (proses terpisah dari notebook).

Jalankan:  python verify_inference.py
"""
import json
from pathlib import Path

import joblib
import sklearn

BASE = Path(__file__).resolve().parent
model = joblib.load(BASE / "model" / "sentiment_pipeline.joblib")
meta = json.loads((BASE / "model" / "metadata.json").read_text())
thr = meta["threshold_positive"]

print(f"sklearn saat ini : {sklearn.__version__}  | saat training: {meta['sklearn_version']}")
print(f"threshold        : {thr}")
print("input            : 2 field -> title (opsional), text (wajib)\n")

# Contoh kalimat bebas untuk uji coba; ganti sesuka Anda
samples = [
    ("Broke after a week", "Disc was scratched and the game crashes constantly. Total waste."),
    ("Hours of fun", "Great story, smooth controls, totally worth the price."),
    ("", "It runs fine but the price is a bit high for what you get."),
]

for title, text in samples:
    p = float(model.predict_proba([f"{title}. {text}".strip()])[0, 1])
    label = "positif" if p >= thr else "negatif"
    print({"title": title, "text": text[:45] + "...", "label": label, "probability_positive": round(p, 4)})
