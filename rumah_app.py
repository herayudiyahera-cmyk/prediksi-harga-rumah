import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="centered",
)

MODEL_PATH = "model_harga_rumah_pipeline.pkl"

# Rentang data latih (dipakai untuk peringatan ekstrapolasi)
RENTANG_LATIH = {
    "luas_bangunan": (36, 220),
    "luas_tanah": (60, 357),
    "kamar_tidur": (1, 6),
    "usia_bangunan": (0, 24),
}

# Rata-rata harga pada dataset latih untuk grafik pembanding
RATA_RATA_LOKASI = {
    "Pedesaan": 2105.39,
    "Pinggiran Kota": 2215.16,
    "Pusat Kota": 2667.51,
}


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


# Muat model dengan penanganan error ramah pengguna
try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada dalam satu folder dengan rumah_app.py."
    )
    st.stop()
except Exception:
    st.error(
        "Model gagal dimuat. Periksa kembali kompatibilitas versi library "
        "dan integritas file model."
    )
    st.stop()

st.title("🏠 Prediksi Harga Rumah")
st.write(
    "Masukkan spesifikasi rumah untuk mendapatkan estimasi harga jual "
    "dalam satuan **juta Rupiah**."
)

# Informasi singkat model & evaluasi
with st.expander("ℹ️ Informasi Model & Dataset"):
    st.markdown(
        """
        - **Algoritma:** `LinearRegression` dalam `Pipeline` (`StandardScaler` + `OneHotEncoder`)
        - **Dataset:** `dataset_harga_rumah.csv` (250 baris data simulasi, 6 atribut input)
        - **Target:** `harga_juta` (estimasi harga rumah dalam jutaan Rupiah)
        - **Evaluasi Data Uji (20%):** MAE = **121,58 juta** | RMSE = **145,50 juta** | R² = **0,9715**
        """
    )

st.subheader("Input Spesifikasi Rumah")

col1, col2 = st.columns(2)
with col1:
    luas_bangunan = st.number_input(
        "Luas Bangunan (m²)", min_value=0, max_value=1000, value=90, step=5
    )
    kamar_tidur = st.number_input(
        "Jumlah Kamar Tidur", min_value=0, max_value=20, value=3, step=1
    )
    lokasi = st.selectbox(
        "Lokasi",
        options=["Pusat Kota", "Pinggiran Kota", "Pedesaan"],
        index=1,
    )

with col2:
    luas_tanah = st.number_input(
        "Luas Tanah (m²)", min_value=0, max_value=1500, value=120, step=5
    )
    usia_bangunan = st.number_input(
        "Usia Bangunan (tahun)", min_value=0, max_value=100, value=5, step=1
    )
    kondisi_bangunan = st.radio(
        "Kondisi Bangunan",
        options=["Baru", "Terawat", "Perlu Renovasi"],
        index=1,
        horizontal=True,
    )

if st.button("Prediksi Harga Rumah", type="primary"):
    # 1. Validasi input wajib positif
    if luas_bangunan <= 0 or luas_tanah <= 0 or kamar_tidur <= 0:
        st.error(
            "Input tidak valid: luas bangunan, luas tanah, dan jumlah kamar tidur "
            "harus lebih besar dari 0."
        )
        st.stop()

    # 2. Peringatan jika nilai berada di luar rentang data latih
    nilai_input = {
        "luas_bangunan": luas_bangunan,
        "luas_tanah": luas_tanah,
        "kamar_tidur": kamar_tidur,
        "usia_bangunan": usia_bangunan,
    }
    di_luar_rentang = [
        f"{kol.replace('_', ' ').title()} ({val}, rentang latih {lo}–{hi})"
        for kol, val in nilai_input.items()
        for lo, hi in [RENTANG_LATIH[kol]]
        if val < lo or val > hi
    ]
    if di_luar_rentang:
        st.warning(
            "Perhatian (ekstrapolasi): input berikut berada di luar rentang data latih "
            "sehingga hasil prediksi bisa kurang akurat: "
            + "; ".join(di_luar_rentang)
            + "."
        )

    if luas_bangunan > luas_tanah * 2.5:
        st.warning(
            "Rasio luas bangunan terhadap luas tanah cukup ekstrem. "
            "Pastikan angka yang dimasukkan sudah benar."
        )

    # 3. Prediksi dengan penanganan error
    input_df = pd.DataFrame(
        [
            {
                "luas_bangunan": luas_bangunan,
                "luas_tanah": luas_tanah,
                "kamar_tidur": kamar_tidur,
                "usia_bangunan": usia_bangunan,
                "lokasi": lokasi,
                "kondisi_bangunan": kondisi_bangunan,
            }
        ]
    )

    try:
        hasil_mentah = float(model.predict(input_df)[0])
    except Exception:
        st.error(
            "Terjadi kegagalan saat memproses prediksi. "
            "Silakan periksa kembali input atau coba beberapa saat lagi."
        )
        st.stop()

    hasil_prediksi = max(hasil_mentah, 0.0)
    if hasil_mentah < 0:
        st.warning(
            "Nilai prediksi mentah negatif karena kombinasi input ekstrem; "
            "hasil ditampilkan sebagai Rp 0 juta."
        )

    st.success(f"Estimasi Harga Rumah: **Rp {hasil_prediksi:,.2f} juta**")
    st.metric(
        label="Setara dalam Miliar Rupiah",
        value=f"Rp {hasil_prediksi / 1000:,.2f} miliar",
    )

    # 4. Visualisasi pembanding terhadap rata-rata lokasi
    st.subheader("Perbandingan dengan Rata-rata Harga per Lokasi")
    data_grafik = pd.DataFrame(
        {
            "Kategori": [
                "Rata-rata Pedesaan",
                "Rata-rata Pinggiran Kota",
                "Rata-rata Pusat Kota",
                "Prediksi Rumah Anda",
            ],
            "Harga (juta Rp)": [
                RATA_RATA_LOKASI["Pedesaan"],
                RATA_RATA_LOKASI["Pinggiran Kota"],
                RATA_RATA_LOKASI["Pusat Kota"],
                round(hasil_prediksi, 2),
            ],
        }
    ).set_index("Kategori")
    st.bar_chart(data_grafik)