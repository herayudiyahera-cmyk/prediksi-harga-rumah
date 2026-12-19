# Prediksi Harga Rumah (Streamlit)

Aplikasi web berbasis Streamlit untuk memprediksi estimasi harga rumah (dalam jutaan Rupiah) menggunakan model Regresi Linear Berganda yang disimpan dalam satu `Pipeline` bersama tahap preprocessing.

## Deskripsi Dataset
- **Nama file:** `dataset_harga_rumah.csv` (dataset simulasi/sintetis untuk praktikum Modul 10)
- **Jumlah data:** 250 baris, 6 fitur input (4 numerik, 2 kategorikal), 1 target (`harga_juta`)
- **Fitur:** `luas_bangunan`, `luas_tanah`, `kamar_tidur`, `usia_bangunan`, `lokasi`, `kondisi_bangunan`

## Keterangan Model
- **Preprocessing:** `StandardScaler` untuk fitur numerik dan `OneHotEncoder(handle_unknown="ignore")` untuk fitur kategorikal (`ColumnTransformer`)
- **Algoritma:** `LinearRegression`
- **Serialisasi:** Disimpan sebagai `model_harga_rumah_pipeline.pkl` menggunakan `joblib`
- **Metrik Evaluasi (test size 20%, `random_state=42`):**
  - MAE: 121,58 juta
  - RMSE: 145,50 juta
  - R²: 0,9715

## Cara Menjalankan secara Lokal
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt

## Tautan Aplikasi Online
- Streamlit Community Cloud: https://prediksi-harga-rumah-demo.streamlit.app
