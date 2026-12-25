# Prediksi Risiko SPPG Program MBG
Proyek klasifikasi KNN dan Gaussian Naive Bayes, dengan notebook eksperimen dan aplikasi Streamlit.

## Isi
- `Prediksi-Resiko-SPPG-MBG-KNN-Naive-Bayes.ipynb`: eksperimen dan evaluasi.
- `indonesia_mbg_nationwide_enriched_2026.csv`: dataset.
- `app.py`: antarmuka prediksi dan evaluasi.
- `requirements.txt`: dependensi Python.

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
Jalankan notebook dari folder yang sama dengan CSV. Pembacaan data pada notebook telah diubah agar menggunakan CSV lokal.

## Kelas
Berisiko = Marginal-Quality-At-Risk dan Non-Compliant-Intervention-Required.
Fitur model hanya tujuh fitur logistik yang tersedia saat makanan tiba di sekolah.

## Deploy
Unggah semua berkas ke GitHub, lalu hubungkan repository ke Streamlit Community Cloud dan pilih `app.py` sebagai entrypoint. Pelatihan awal KNN melakukan grid search dan dapat memerlukan waktu.

## Sumber data
Dataset pada notebook merujuk Kaggle: `luthfimuthathohirin/indonesia-makan-bergizi-gratis-mbg-telemetry`. Periksa lisensi dan izin redistribusi sebelum mempublikasikan CSV.
