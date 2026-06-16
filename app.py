import streamlit as st
from joblib import load
import numpy as np

# Load model
model = load("model_mobil.joblib")

st.set_page_config(
    page_title="Prediksi Kualitas Mobil",
    page_icon="🚗"
)

st.title("🚗 Prediksi Kualitas Mobil")
st.write("Masukkan karakteristik mobil untuk mengetahui kualitasnya")

# =========================
# INFO MODEL (SIDEBAR)
# =========================

MODEL_ACCURACY = 0.9726  # hasil accuracy_score pada data uji (lihat notebook training)

# =========================
# DESKRIPSI TIAP KATEGORI
# =========================

buying_desc = {
    "low": "< 100 juta",
    "med": "100 - 200 juta",
    "high": "200 - 400 juta",
    "vhigh": "> 400 juta"
}

maint_desc = {
    "low": "< 1 juta/tahun",
    "med": "1 - 3 juta/tahun",
    "high": "3 - 6 juta/tahun",
    "vhigh": "> 6 juta/tahun"
}

lug_desc = {
    "small": "Bagasi kecil (< 250 liter)",
    "med": "Bagasi sedang (250 - 450 liter)",
    "big": "Bagasi besar (> 450 liter)"
}

safety_desc = {
    "low": "Fitur keselamatan dasar",
    "med": "ABS + Airbag",
    "high": "ABS + Airbag + fitur keamanan lengkap"
}

# =========================
# INPUT (keterangan langsung tampil di pilihan)
# =========================

buying = st.selectbox(
    "Harga Beli",
    ['vhigh', 'high', 'med', 'low'],
    format_func=lambda x: f"{x.upper()} ({buying_desc[x]})"
)

maint = st.selectbox(
    "Biaya Maintenance",
    ['vhigh', 'high', 'med', 'low'],
    format_func=lambda x: f"{x.upper()} ({maint_desc[x]})"
)

doors = st.selectbox(
    "Jumlah Pintu",
    [2, 3, 4, 5],
    format_func=lambda x: f"{x} Pintu"
)

persons = st.selectbox(
    "Kapasitas Penumpang",
    [2, 4, 5],
    format_func=lambda x: f"{x} Orang"
)

lug_boot = st.selectbox(
    "Ukuran Bagasi",
    ['small', 'med', 'big'],
    format_func=lambda x: f"{x.upper()} - {lug_desc[x]}"
)

safety = st.selectbox(
    "Tingkat Keamanan",
    ['low', 'med', 'high'],
    format_func=lambda x: f"{x.upper()} - {safety_desc[x]}"
)

# =========================
# MAPPING INPUT
# =========================

buying_map = {
    "low": 0,
    "med": 1,
    "high": 2,
    "vhigh": 3
}

maint_map = {
    "low": 0,
    "med": 1,
    "high": 2,
    "vhigh": 3
}

lug_map = {
    "small": 0,
    "med": 1,
    "big": 2
}

safety_map = {
    "low": 0,
    "med": 1,
    "high": 2
}

# =========================
# PREDIKSI
# =========================

if st.button("🔍 Prediksi"):

    data = np.array([[
        buying_map[buying],
        maint_map[maint],
        doors,
        persons,
        lug_map[lug_boot],
        safety_map[safety]
    ]])

    hasil = model.predict(data)

    label_map = {
        0: "unacc",
        1: "acc",
        2: "vgood",
        3: "good"
    }

    prediksi = label_map[int(hasil[0])]

    st.success(f"Hasil Prediksi: {prediksi.upper()}")

    st.caption(
        f"📊 Model ini punya akurasi **{MODEL_ACCURACY * 100:.1f}%** pada data uji "
        "(diuji dengan 30% data, di luar data yang dipakai untuk melatih model)."
    )

    # Keterangan hasil
    if prediksi == "unacc":
        st.error("""
        ❌ **UNACC (Unacceptable)**

        Mobil tidak direkomendasikan karena memiliki kombinasi fitur,
        harga, atau keamanan yang kurang baik.
        """)

    elif prediksi == "acc":
        st.warning("""
        ⚠️ **ACC (Acceptable)**

        Mobil cukup layak digunakan namun masih memiliki beberapa
        keterbatasan dibanding kategori yang lebih tinggi.
        """)

    elif prediksi == "good":
        st.success("""
        ✅ **GOOD**

        Mobil memiliki kualitas yang baik, nyaman digunakan,
        dan direkomendasikan untuk dipilih.
        """)

    elif prediksi == "vgood":
        st.balloons()

        st.success("""
        🏆 **VERY GOOD**

        Mobil memiliki kualitas sangat baik dengan kombinasi
        harga, kapasitas, bagasi, dan keamanan yang optimal.
        Sangat direkomendasikan.
        """)
