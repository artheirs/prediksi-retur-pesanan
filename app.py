import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent
BIRU, ORANYE = "#257de0", "#f47230"

LABEL = {
    "support_contact_count": "Kontak ke layanan dukungan",
    "survey_satisfaction_score": "Skor survei kepuasan",
    "order_amount_hike_pct": "Kenaikan nilai pesanan (%)",
    "customer_rating": "Rating pelanggan",
    "warehouse_processing_hours": "Lama proses di gudang (jam)",
    "promised_delivery_days": "Janji lama pengiriman (hari)",
    "account_age_months": "Usia akun (bulan)",
    "order_priority": "Prioritas pesanan",
    "customer_segment": "Segmen pelanggan",
    "delivery_status": "Status pengiriman",
    "shipping_method": "Metode pengiriman",
}
PENJELASAN = {
    "support_contact_count": "Berapa kali pelanggan menghubungi layanan dukungan, 0 sampai 10 kali.",
    "survey_satisfaction_score": "Nilai survei pelanggan, 1 (sangat tidak puas) sampai 10 (sangat puas).",
    "order_amount_hike_pct": "Persentase kenaikan nilai pesanan. Di data latih nilainya 11 sampai 30 persen.",
    "customer_rating": "Rating pelanggan terhadap pesanan, 1 sampai 5.",
    "warehouse_processing_hours": "Waktu dari pesanan masuk sampai selesai diproses gudang.",
    "promised_delivery_days": "Estimasi lama pengiriman yang dijanjikan kepada pelanggan.",
    "account_age_months": "Lama akun pelanggan terdaftar.",
    "order_priority": "Tingkat prioritas pesanan.",
    "customer_segment": "Kelompok pelanggan.",
    "delivery_status": "Status pengiriman terakhir.",
    "shipping_method": "Layanan pengiriman yang dipilih.",
}
PILIHAN = {
    "order_priority": {"low": "Rendah", "normal": "Normal", "high": "Tinggi", "urgent": "Mendesak"},
    "customer_segment": {"consumer": "Perorangan", "small business": "Usaha kecil",
                         "enterprise": "Perusahaan", "premium": "Premium"},
    "delivery_status": {"delivered": "Terkirim", "in transit": "Dalam perjalanan",
                        "delayed": "Terlambat", "failed delivery": "Gagal kirim"},
    "shipping_method": {"standard": "Standar", "economy": "Ekonomi", "express": "Ekspres",
                        "same day": "Hari yang sama", "international": "Internasional"},
}

st.set_page_config(page_title="Prediksi Retur Pesanan", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    model = joblib.load(FOLDER / "model_retur.joblib")
    info = json.loads((FOLDER / "info_model.json").read_text(encoding="utf-8"))
    return model, info


def koma(nilai, desimal=1):
    return f"{nilai:.{desimal}f}".replace(".", ",")


def pengaruh_fitur(model, info, pesanan):
    """Menghitung dorongan tiap fitur terhadap skor, dibanding rata-rata pesanan di data latih."""
    olahan = model.named_steps["prep"].transform(pesanan)
    olahan = np.asarray(olahan.todense() if hasattr(olahan, "todense") else olahan).ravel()
    dorongan = model.named_steps["model"].coef_[0] * (olahan - np.array(info["rata_rata_olahan"]))
    tabel = pd.DataFrame({"fitur": info["asal_kolom"], "dorongan": dorongan})
    tabel = tabel.groupby("fitur", as_index=False)["dorongan"].sum()
    tabel["label"] = tabel["fitur"].map(LABEL)
    tabel["arah"] = np.where(tabel["dorongan"] > 0, "Menaikkan risiko", "Menurunkan risiko")
    return tabel.sort_values("dorongan", key=abs, ascending=False)


def grafik_batang(data, nilai, judul, warna=None):
    sumbu_y = alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=260))
    dasar = alt.Chart(data).mark_bar(size=16, cornerRadiusEnd=3).encode(
        x=alt.X(f"{nilai}:Q", title=judul), y=sumbu_y,
        tooltip=[alt.Tooltip("label:N", title="Fitur"), alt.Tooltip(f"{nilai}:Q", title=judul, format=".3f")])
    if warna:
        dasar = dasar.encode(color=alt.Color("arah:N", legend=None, scale=alt.Scale(
            domain=["Menaikkan risiko", "Menurunkan risiko"], range=[ORANYE, BIRU])))
    else:
        dasar = dasar.encode(color=alt.value(BIRU))
    return dasar.properties(height=alt.Step(32))


try:
    model, info = muat_model()
except Exception:
    st.error("Model tidak dapat dimuat. Pastikan berkas model_retur.joblib dan info_model.json tersedia.")
    st.stop()

st.title("Prediksi Retur Pesanan")
st.write("Isi data pesanan untuk memperkirakan apakah pelanggan akan mengajukan retur.")

tab_prediksi, tab_model, tab_fitur = st.tabs(["Prediksi", "Kinerja model", "Penjelasan fitur"])

with tab_prediksi:
    kolom_form, kolom_hasil = st.columns([1.15, 1], gap="large")

    with kolom_form, st.form("pesanan"):
        st.markdown("#### Interaksi pelanggan")
        a, b = st.columns(2)
        kontak = a.number_input(LABEL["support_contact_count"], 0, 10, 1, help=PENJELASAN["support_contact_count"])
        rating = b.select_slider(LABEL["customer_rating"], [1, 2, 3, 4, 5], 4, help=PENJELASAN["customer_rating"])
        survei = a.number_input(LABEL["survey_satisfaction_score"], 1.0, 10.0, 6.4, 0.1, format="%.1f",
                                help=PENJELASAN["survey_satisfaction_score"])
        tanpa_survei = a.checkbox("Survei belum diisi")
        kenaikan = b.number_input(LABEL["order_amount_hike_pct"], 11.0, 30.0, 16.3, 0.1, format="%.1f",
                                  help=PENJELASAN["order_amount_hike_pct"])
        tanpa_kenaikan = b.checkbox("Kenaikan tidak tercatat")

        st.markdown("#### Pelanggan")
        a, b = st.columns(2)
        usia = a.slider(LABEL["account_age_months"], 0, 21, 9,
                        help="Geser ke 21 untuk akun yang berusia lebih dari 20 bulan.")
        segmen = b.selectbox(LABEL["customer_segment"], list(PILIHAN["customer_segment"]),
                             format_func=PILIHAN["customer_segment"].get)

        st.markdown("#### Pengiriman")
        a, b = st.columns(2)
        prioritas = a.selectbox(LABEL["order_priority"], list(PILIHAN["order_priority"]), index=1,
                                format_func=PILIHAN["order_priority"].get)
        metode = b.selectbox(LABEL["shipping_method"], list(PILIHAN["shipping_method"]),
                             format_func=PILIHAN["shipping_method"].get)
        status = a.selectbox(LABEL["delivery_status"], list(PILIHAN["delivery_status"]),
                             format_func=PILIHAN["delivery_status"].get)
        janji = b.number_input(LABEL["promised_delivery_days"], 0, 15, 6, help=PENJELASAN["promised_delivery_days"])
        gudang = a.number_input(LABEL["warehouse_processing_hours"], 1.0, 48.0, 12.0, 0.5, format="%.1f",
                                help=PENJELASAN["warehouse_processing_hours"])

        kirim = st.form_submit_button("Hitung risiko retur", type="primary", width="stretch")

    with kolom_hasil:
        st.markdown("#### Hasil prediksi")
        if not kirim:
            st.info("Belum ada hasil. Isi formulir, lalu tekan tombol Hitung risiko retur.")
        else:
            pesanan = pd.DataFrame([{
                "support_contact_count": kontak,
                "survey_satisfaction_score": np.nan if tanpa_survei else survei,
                "order_amount_hike_pct": np.nan if tanpa_kenaikan else kenaikan,
                "customer_rating": rating,
                "warehouse_processing_hours": gudang,
                "promised_delivery_days": janji,
                "account_age_months": usia,
                "order_priority": prioritas,
                "customer_segment": segmen,
                "delivery_status": status,
                "shipping_method": metode,
            }])[info["fitur"]]
            try:
                skor = float(model.predict_proba(pesanan)[0, 1])
                faktor = pengaruh_fitur(model, info, pesanan).head(5)
            except Exception:
                st.error("Prediksi gagal dihitung. Periksa kembali isian formulir, lalu coba lagi.")
                st.stop()

            if skor >= 0.5:
                st.warning("**Berpotensi diretur.** Pesanan ini sebaiknya ditindaklanjuti lebih dulu.")
            else:
                st.success("**Kemungkinan tidak diretur.** Pesanan ini tidak perlu penanganan khusus.")
            st.metric("Skor risiko retur", f"{koma(skor * 100)} dari 100")
            st.progress(skor)
            st.write("Skor 50 ke atas digolongkan sebagai berpotensi retur.")

            st.markdown("##### Lima faktor yang paling memengaruhi hasil ini")
            st.altair_chart(grafik_batang(faktor, "dorongan", "Dorongan terhadap skor", warna=True), width="stretch")
            st.write("Batang oranye ke kanan menaikkan risiko, batang biru ke kiri menurunkan risiko. "
                       "Pembandingnya adalah rata-rata pesanan di data latih.")

with tab_model:
    m = info["metrik_uji"]
    st.subheader(info["nama_model"])
    st.write(f"Dilatih dengan {info['jumlah_latih']:,} pesanan dan diuji pada {info['jumlah_uji']:,} pesanan lain "
             "yang tidak ikut dilatih.".replace(",", "."))
    for kol, (nama, kunci) in zip(st.columns(4), [("Accuracy", "accuracy"), ("Precision", "precision"),
                                                  ("Recall", "recall"), ("F1-score", "f1")]):
        kol.metric(nama, f"{koma(m[kunci] * 100)}%")
    st.write(f"Dari setiap 100 pesanan yang diretur, model menemukan sekitar {m['recall'] * 100:.0f}. "
             f"Dari setiap 100 pesanan yang ditandai berpotensi retur, sekitar {m['precision'] * 100:.0f} benar-benar diretur.")

    st.markdown("##### Fitur yang paling berpengaruh")
    penting = pd.DataFrame(info["kepentingan_fitur"]).query("nilai > 0.001")
    penting["label"] = penting["fitur"].map(LABEL)
    st.altair_chart(grafik_batang(penting, "nilai", "Penurunan F1 jika fitur diacak"), width="stretch")

with tab_fitur:
    st.subheader("Data yang dipakai model")
    st.table(pd.DataFrame({"Keterangan": [PENJELASAN[f] for f in info["fitur"]]},
                          index=pd.Index([LABEL[f] for f in info["fitur"]], name="Fitur")))
