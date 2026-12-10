import json
import os
import pickle
import re
import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

st.set_page_config(
    page_title="MangroveWatch Indonesia",
    page_icon="🌿",
    layout="wide",
)

BASE_DIR = "/root/projects/mangrovewatch"
DATA_PATH = os.path.join(BASE_DIR, "data", "labeled_news.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "mangrove_pipeline.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")
CM_PATH = os.path.join(BASE_DIR, "models", "confusion_matrix.png")


@st.cache_resource
def load_assets():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    stemmer = StemmerFactory().create_stemmer()
    stopwords = set(StopWordRemoverFactory().get_stop_words())
    stopwords.update({"antara", "detik", "detikcom", "cnn", "indonesia", "jakarta", "com", "baca", "juga"})
    return model, metrics, stemmer, stopwords


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def preprocess(text, stemmer, stopwords):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 2 and t not in stopwords]
    return " ".join(stemmer.stem(t) for t in tokens)


model, metrics, stemmer, stopwords = load_assets()
df = load_data()

st.title("MangroveWatch Indonesia")
st.caption("Dashboard Pemantauan dan Klasifikasi Berita Ekosistem Mangrove Berbasis Supervised NLP (TF-IDF + Linear SVM)")

# KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Artikel Terkurasi", f"{metrics['total_curated']}")
c2.metric("Isu Ancaman / Degradasi", f"{metrics['class_distribution']['Ancaman (1)']}")
c3.metric("Isu Restorasi / Pemulihan", f"{metrics['class_distribution']['Restorasi (0)']}")
c4.metric("Akurasi Uji (Linear SVM)", f"{metrics['svm']['accuracy']}%", f"5-Fold CV: {metrics['cv_5fold_accuracy']}%")

st.divider()

tab1, tab2, tab3 = st.tabs(["Ringkasan & Evaluasi Model", "Feed Berita Terklasifikasi", "Uji Prediksi AI Langsung"])

with tab1:
    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("Distribusi Topik & Sebaran Wilayah")
        reg_counts = df[df["region"] != "Nasional / Lainnya"]["region"].value_counts().head(10)
        st.bar_chart(reg_counts)
        st.caption("10 wilayah/provinsi yang paling sering disebut dalam berita ekosistem mangrove (Antara News & Detik.com).")

    with col_right:
        st.subheader("Evaluasi Perbandingan Model")
        eval_df = pd.DataFrame([
            {
                "Model": "Multinomial Naive Bayes",
                "Accuracy (%)": metrics["mnb"]["accuracy"],
                "Precision Ancaman (%)": metrics["mnb"]["precision_threat"],
                "Recall Ancaman (%)": metrics["mnb"]["recall_threat"],
                "F1-Score (%)": metrics["mnb"]["f1_threat"],
            },
            {
                "Model": "Linear SVM (Terpilih)",
                "Accuracy (%)": metrics["svm"]["accuracy"],
                "Precision Ancaman (%)": metrics["svm"]["precision_threat"],
                "Recall Ancaman (%)": metrics["svm"]["recall_threat"],
                "F1-Score (%)": metrics["svm"]["f1_threat"],
            },
        ])
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
        if os.path.exists(CM_PATH):
            st.image(CM_PATH, caption="Confusion Matrix Linear SVM pada 20% Data Uji (62 Artikel)", width=380)

with tab2:
    st.subheader("Daftar Artikel Berita Terklasifikasi")
    f1, f2, f3 = st.columns(3)
    with f1:
        kat = st.selectbox("Filter Kategori", ["Semua", "Ancaman / Degradasi", "Restorasi / Pemulihan"])
    with f2:
        portal = st.selectbox("Filter Portal", ["Semua"] + sorted(df["portal"].unique().tolist()))
    with f3:
        search_q = st.text_input("Cari Kata Kunci Judul/Wilayah", "")

    filtered = df.copy()
    if kat != "Semua":
        filtered = filtered[filtered["label_name"] == kat]
    if portal != "Semua":
        filtered = filtered[filtered["portal"] == portal]
    if search_q.strip():
        q = search_q.strip().lower()
        filtered = filtered[
            filtered["title"].str.lower().str.contains(q, na=False)
            | filtered["region"].str.lower().str.contains(q, na=False)
        ]

    st.write(f"Menampilkan **{len(filtered)}** artikel:")
    view_df = filtered[["date", "portal", "region", "label_name", "title", "url"]].rename(
        columns={
            "date": "Tanggal",
            "portal": "Portal",
            "region": "Wilayah",
            "label_name": "Klasifikasi AI",
            "title": "Judul Berita",
            "url": "Tautan Sumber",
        }
    )
    st.dataframe(
        view_df,
        use_container_width=True,
        hide_index=True,
        column_config={"Tautan Sumber": st.column_config.LinkColumn("Tautan Sumber")},
    )

with tab3:
    st.subheader("Uji Klasifikasi Teks Berita Baru")
    col_ex1, col_ex2 = st.columns(2)
    sample_threat = (
        "Penebangan Liar dan Limbah Tambak Rusak Ratusan Hektare Hutan Mangrove Pesisir. "
        "Warga melaporkan aktivitas pembabatan bakau secara ilegal untuk pembukaan lahan tambak udang "
        "yang memicu abrasi parah di wilayah pesisir."
    )
    sample_restor = (
        "Pemprov dan Komunitas Pesisir Tanam 10.000 Bibit Mangrove untuk Rehabilitasi Pantai. "
        "Program pelestarian dan penghijauan ekosistem bakau ini melibatkan nelayan lokal guna mencegah "
        "abrasi dan menjaga habitat biota laut."
    )
    if "demo_text" not in st.session_state:
        st.session_state.demo_text = sample_threat

    if col_ex1.button("Pakai Contoh Berita Ancaman"):
        st.session_state.demo_text = sample_threat
    if col_ex2.button("Pakai Contoh Berita Restorasi"):
        st.session_state.demo_text = sample_restor

    user_input = st.text_area("Masukkan Judul & Paragraf Berita Mangrove:", key="demo_text", height=130)
    if st.button("Klasifikasikan Berita", type="primary"):
        if not user_input.strip():
            st.warning("Teks berita tidak boleh kosong.")
        else:
            cleaned = preprocess(user_input, stemmer, stopwords)
            pred = int(model.predict([cleaned])[0])
            probs = model.predict_proba([cleaned])[0]
            conf = float(probs[pred]) * 100
            label_str = "Ancaman / Degradasi" if pred == 1 else "Restorasi / Pemulihan"

            if pred == 1:
                st.error(f"Hasil Prediksi: **{label_str}** (Tingkat Keyakinan: **{conf:.1f}%**)")
            else:
                st.success(f"Hasil Prediksi: **{label_str}** (Tingkat Keyakinan: **{conf:.1f}%**)")

            with st.expander("Lihat Hasil Preprocessing PySastrawi"):
                st.code(cleaned, language="text")
