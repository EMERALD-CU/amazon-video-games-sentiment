# Sentimen Ulasan Produk Video Games (Kasus B)

Klasifikasi ulasan **negatif (rating 1-2)** vs **positif (rating 4-5)**, rating 3 dibuang. Data: Amazon Reviews 2023, kategori Video_Games, ulasan s.d. 31 Des 2019. Input: judul + teks ulasan. Metrik: **macro-F1** (rata-rata F1 negatif dan F1 positif).

## Metode
- **Fitur:** TF-IDF unigram+bigram (`min_df=3`, maks 300 ribu fitur, `sublinear_tf`).
- **Model:** Logistic Regression `class_weight="balanced"`, C=8 (dipilih dari {1, 2, 4, 8, 16, 32} di data validasi).
- **Threshold:** probabilitas positif dipotong di **0,29** (ditala di validasi, rentang 0,20-0,80) untuk memaksimalkan macro-F1.
- **Pembersihan:** duplikat teks dibuang (salinan paling awal dipertahankan). Judul otomatis Amazon seperti "Five Stars" (**20,5%** ulasan) dikosongkan karena hanya mengulang rating.
- Model disimpan sebagai satu pipeline: `model/sentiment_pipeline.joblib` (6,2 MB) + `model/metadata.json`.

## Alasan memilih
- Kelas sangat timpang (negatif ±19%), jadi akurasi menyesatkan. `class_weight` dan penalaan threshold menjaga performa kelas negatif, yang paling penting bagi tim produk.
- Model linear di atas TF-IDF cepat dilatih pada ratusan ribu ulasan, ringan saat inferensi, mudah dideploy (satu file), dan koefisiennya bisa diinterpretasi.
- Pembanding: baseline kelas mayoritas.

## Pembagian data (berdasarkan waktu)
File dibaca per baris dengan sampling acak 30% (seed 42), menghasilkan 767.595 ulasan setelah filter dan dedup.

| Split | Periode | n | % negatif |
|---|---|---|---|
| Train | s.d. Des 2018 | 648.353 | 19,10 |
| Validasi | Jan-Jun 2019 | 58.049 | 18,18 |
| Test | Jul-Des 2019 | 61.193 | 18,51 |

Alasan: model dipakai untuk ulasan baru, jadi evaluasi meniru masa depan. Validasi dipakai memilih C dan threshold; test hanya untuk skor akhir. Distribusi kelas validasi/test tidak diubah.

## Skor di data validasi
| Model | Macro-F1 validasi | Macro-F1 test |
|---|---|---|
| Baseline kelas mayoritas | 0,45 | - |
| TF-IDF + LR (threshold 0,5) | 0,9427 | - |
| **TF-IDF + LR (threshold 0,29)** | **0,9464** | **0,9448** |

F1 validasi per kelas: **negatif 0,9122**, positif 0,9806 (recall negatif 0,909, presisi negatif 0,915).

**Ablasi judul otomatis:** tanpa dikosongkan, skor 0,9461 (validasi) / 0,9444 (test), selisih tak berarti (<0,0005). Pembersihan tetap dipakai agar model tidak bergantung pada judul yang hanya mengulang rating. Catatan: kedua run memakai himpunan data yang sedikit berbeda karena dedup.

## Cara menjalankan
```bash
pip install -r requirements.txt
hf download McAuley-Lab/Amazon-Reviews-2023 raw/review_categories/Video_Games.jsonl --repo-type=dataset --local-dir data
jupyter nbconvert --to notebook --execute sentimen_video_games.ipynb
```
Memuat model:
```python
import joblib, json
model = joblib.load("model/sentiment_pipeline.joblib")
thr = json.load(open("model/metadata.json"))["threshold_positive"]
p = model.predict_proba(["Judul. Teks ulasan"])[0, 1]
print("positif" if p >= thr else "negatif")
```
