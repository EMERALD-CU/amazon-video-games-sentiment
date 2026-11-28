# Dokumentasi API: Sentimen Ulasan Video Games (Case B)

Model: TF-IDF (1-2 kata) + Regresi Logistik, macro-F1 validasi 0,9464 / test 0,9448.
Label berdasarkan rating: 1-2 negative, 4-5 positive.

## Base URL
`<ISI-URL-PUBLIK>` (lokal: `http://127.0.0.1:8000`)

## Autentikasi
Header `x-api-key: <KUNCI>` (static key). Tersedia pada dokumen.

## Endpoint
| Method | Path | Auth | Fungsi |
|---|---|---|---|
| GET | `/health` | tidak | cek service dan model |
| POST | `/sentiment/predict` | ya | prediksi sentimen satu ulasan (alias: `/predict`) |

## Request `/sentiment/predict`
```json
{"title": "Mantap", "text": "Fantastic game, great story and gameplay."}
```
| Field | Tipe | Wajib | Aturan |
|---|---|---|---|
| `text` | string | **ya** | tidak kosong, maks 10.000 karakter |
| `title` | string | tidak | boleh tidak dikirim atau null |

## Response 200
```json
{"model_name": "sentiment-tfidf-logreg", "model_version": "<12 hex>", "label": "positive",
 "score": <0-1>, "threshold": 0.29, "status": "ok"}
```
`score` = peluang ulasan positif. `label` = `positive` bila `score >= threshold`.

## Response error
```json
{"status": "error", "message": "...", "errors": [{"field": "text", "message": "..."}]}
```
| Kasus | Status |
|---|---|
| header `x-api-key` tidak ada atau salah | 401 |
| `text` kosong, hilang, bertipe salah, atau > 10.000 karakter | 422 |
| `title` tidak dikirim, atau input hanya emoji | 200 |

## Catatan
- Judul otomatis seperti "Five Stars" diabaikan (sama seperti saat training).
- Server gratis tidur saat tidak dipakai; permintaan pertama bisa 30-60 detik.
