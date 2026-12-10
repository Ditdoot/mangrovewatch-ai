import json
import os
import pickle
import re
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

st.set_page_config(
    page_title="MangroveWatch Indonesia — AI News Monitor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean academic styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1200px; }
    .mw-header {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1B4332;
        border-radius: 8px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1.1rem;
    }
    .mw-title { font-size: 1.65rem; font-weight: 700; color: #0F172A; margin: 0 0 0.25rem 0; }
    .mw-sub { font-size: 0.95rem; color: #475569; margin: 0 0 0.55rem 0; }
    .mw-meta { font-size: 0.82rem; color: #64748B; margin: 0; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
    }
    .kpi-label { font-size: 0.8rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-val { font-size: 1.7rem; font-weight: 700; color: #0F172A; margin: 0.15rem 0; }
    .kpi-sub { font-size: 0.8rem; color: #475569; }
    </style>
    """,
    unsafe_allow_html=True,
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

# Header Card
st.markdown(
    """
    <div class="mw-header">
        <div class="mw-title">MangroveWatch Indonesia</div>
        <div class="mw-sub">Sistem Pemantauan dan Klasifikasi Berita Ekosistem Mangrove Berbasis Supervised NLP (TF-IDF + Linear SVM)</div>
        <div class="mw-meta">COMP6468031 Artificial Intelligence &nbsp;|&nbsp; Tim: Alexandra Anindita Purnadi (Ketua), Muhamad Khanza Agaswidad, Keisha Calluella Wahyudi &nbsp;|&nbsp; Sumber: Antara News &amp; Detik.com</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI Row
total_cur = metrics["total_curated"]
n_threat = metrics["class_distribution"]["Ancaman (1)"]
n_restor = metrics["class_distribution"]["Restorasi (0)"]
pct_threat = (n_threat / total_cur) * 100
pct_restor = (n_restor / total_cur) * 100

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Korpus Berita Terkurasi</div>'
        f'<div class="kpi-val">{total_cur}</div>'
        f'<div class="kpi-sub">Dari {metrics["total_raw_scraped"]} artikel dirayapi</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f'<div class="kpi-card" style="border-top: 3px solid #B91C1C;"><div class="kpi-label">Isu Ancaman / Degradasi</div>'
        f'<div class="kpi-val" style="color:#B91C1C;">{n_threat}</div>'
        f'<div class="kpi-sub">{pct_threat:.1f}% dari total korpus</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f'<div class="kpi-card" style="border-top: 3px solid #15803D;"><div class="kpi-label">Isu Restorasi / Pemulihan</div>'
        f'<div class="kpi-val" style="color:#15803D;">{n_restor}</div>'
        f'<div class="kpi-sub">{pct_restor:.1f}% dari total korpus</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f'<div class="kpi-card" style="border-top: 3px solid #1B4332;"><div class="kpi-label">Akurasi Uji (Linear SVM)</div>'
        f'<div class="kpi-val" style="color:#1B4332;">{metrics["svm"]["accuracy"]}%</div>'
        f'<div class="kpi-sub">5-Fold CV: {metrics["cv_5fold_accuracy"]}% (Target &ge; 85%)</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

tab1, tab2, tab3, tab4 = st.tabs([
    "Ringkasan & Sebaran Wilayah",
    "Evaluasi & Metrik Model AI",
    "Feed Berita Terklasifikasi",
    "Uji Prediksi AI Langsung",
])

with tab1:
    col_l, col_r = st.columns([1.35, 1])
    with col_l:
        st.subheader("Top 10 Wilayah yang Disebut dalam Berita")
        reg_df = df[df["region"] != "Nasional / Lainnya"]
        top_regs = reg_df["region"].value_counts().head(10).index.tolist()
        reg_grouped = (
            reg_df[reg_df["region"].isin(top_regs)]
            .groupby(["region", "label_name"])
            .size()
            .reset_index(name="jumlah")
        )
        chart_reg = (
            alt.Chart(reg_grouped)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y("region:N", sort="-x", title="Wilayah / Provinsi"),
                x=alt.X("jumlah:Q", title="Jumlah Artikel"),
                color=alt.Color(
                    "label_name:N",
                    title="Kategori Isu",
                    scale=alt.Scale(
                        domain=["Ancaman / Degradasi", "Restorasi / Pemulihan"],
                        range=["#DC2626", "#15803D"],
                    ),
                ),
                tooltip=["region", "label_name", "jumlah"],
            )
            .properties(height=340)
        )
        st.altair_chart(chart_reg, use_container_width=True)

    with col_r:
        st.subheader("Distribusi Portal Sumber")
        portal_df = df.groupby(["portal", "label_name"]).size().reset_index(name="jumlah")
        chart_portal = (
            alt.Chart(portal_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=56)
            .encode(
                x=alt.X("portal:N", title="Portal Berita", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("jumlah:Q", title="Jumlah Artikel"),
                color=alt.Color(
                    "label_name:N",
                    legend=None,
                    scale=alt.Scale(
                        domain=["Ancaman / Degradasi", "Restorasi / Pemulihan"],
                        range=["#DC2626", "#15803D"],
                    ),
                ),
                tooltip=["portal", "label_name", "jumlah"],
            )
            .properties(height=220)
        )
        st.altair_chart(chart_portal, use_container_width=True)

        st.subheader("Sorotan Berita Ancaman Terbaru")
        threat_top = df[df["label"] == 1][["title", "portal", "url"]].head(5)
        for _, r in threat_top.iterrows():
            st.markdown(f"- [{r['title']}]({r['url']}) *({r['portal']})*")

with tab2:
    st.subheader("Perbandingan Performa: Linear SVM vs Multinomial Naive Bayes")
    c_m1, c_m2 = st.columns([1.2, 1])
    with c_m1:
        eval_df = pd.DataFrame([
            {
                "Model": "Multinomial Naive Bayes (Baseline)",
                "Accuracy (%)": metrics["mnb"]["accuracy"],
                "Precision (%)": metrics["mnb"]["precision_threat"],
                "Recall (%)": metrics["mnb"]["recall_threat"],
                "F1-Score (%)": metrics["mnb"]["f1_threat"],
            },
            {
                "Model": "Linear SVM (C=0.5, Terpilih)",
                "Accuracy (%)": metrics["svm"]["accuracy"],
                "Precision (%)": metrics["svm"]["precision_threat"],
                "Recall (%)": metrics["svm"]["recall_threat"],
                "F1-Score (%)": metrics["svm"]["f1_threat"],
            },
        ])
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

        melted = eval_df.melt(id_vars="Model", var_name="Metrik", value_name="Skor")
        chart_eval = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Metrik:N", title=None),
                y=alt.Y("Skor:Q", scale=alt.Scale(domain=[0, 105]), title="Skor (%)"),
                xOffset="Model:N",
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(range=["#94A3B8", "#1B4332"]),
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["Model", "Metrik", "Skor"],
            )
            .properties(height=250)
        )
        st.altair_chart(chart_eval, use_container_width=True)

    with c_m2:
        st.markdown("**Confusion Matrix (20% Data Uji = 62 Artikel)**")
        if os.path.exists(CM_PATH):
            st.image(CM_PATH, width=360)
        st.info(
            "Linear SVM dipilih sebagai model produksi karena mencapai **Accuracy 98,39%** "
            "(5-Fold CV **89,62%**) dan **Recall 100%** pada kelas Ancaman, sehingga tidak ada berita "
            "kerusakan pesisir yang terlewat pada data uji."
        )

with tab3:
    st.subheader("Daftar Artikel Berita Terklasifikasi")
    f1, f2, f3 = st.columns(3)
    with f1:
        kat = st.selectbox("Filter Kategori", ["Semua", "Ancaman / Degradasi", "Restorasi / Pemulihan"])
    with f2:
        portal = st.selectbox("Filter Portal", ["Semua"] + sorted(df["portal"].unique().tolist()))
    with f3:
        search_q = st.text_input("Cari Kata Kunci Judul / Wilayah", "")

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

    st.caption(f"Menampilkan {len(filtered)} dari {len(df)} artikel terkurasi.")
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
        height=420,
        column_config={"Tautan Sumber": st.column_config.LinkColumn("Tautan Sumber")},
    )

with tab4:
    st.subheader("Uji Klasifikasi Teks Berita Baru (Live Inference)")
    col_ex1, col_ex2, col_ex3 = st.columns(3)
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
    sample_mixed = (
        "Cegah Abrasi Makin Parah, Relawan Lakukan Penanaman Bibit Mangrove di Pesisir Utara. "
        "Kegiatan rehabilitasi ini menargetkan pemulihan kawasan yang sebelumnya terdampak pengikisan pantai."
    )
    if "demo_text" not in st.session_state:
        st.session_state.demo_text = sample_threat

    if col_ex1.button("Contoh 1: Berita Ancaman", use_container_width=True):
        st.session_state.demo_text = sample_threat
    if col_ex2.button("Contoh 2: Berita Restorasi", use_container_width=True):
        st.session_state.demo_text = sample_restor
    if col_ex3.button("Contoh 3: Kasus Campuran (Abrasi + Tanam)", use_container_width=True):
        st.session_state.demo_text = sample_mixed

    user_input = st.text_area("Masukkan Judul & Paragraf Berita Mangrove:", key="demo_text", height=130)
    if st.button("Klasifikasikan Berita", type="primary"):
        if not user_input.strip():
            st.warning("Teks berita tidak boleh kosong.")
        else:
            cleaned = preprocess(user_input, stemmer, stopwords)
            pred = int(model.predict([cleaned])[0])
            probs = model.predict_proba([cleaned])[0]
            p_restor, p_threat = float(probs[0]) * 100, float(probs[1]) * 100
            conf = max(p_restor, p_threat)

            if pred == 1:
                st.error(f"Hasil Prediksi: **Ancaman / Degradasi** (Keyakinan: **{conf:.1f}%**)")
            else:
                st.success(f"Hasil Prediksi: **Restorasi / Pemulihan** (Keyakinan: **{conf:.1f}%**)")

            b1, b2 = st.columns(2)
            b1.progress(int(round(p_threat)), text=f"Probabilitas Ancaman: {p_threat:.1f}%")
            b2.progress(int(round(p_restor)), text=f"Probabilitas Restorasi: {p_restor:.1f}%")

            # Show matched TF-IDF n-grams present in input
            vec = model.named_steps["tfidf"]
            X_vec = vec.transform([cleaned])
            feat_names = np.array(vec.get_feature_names_out())
            nz_idx = X_vec.nonzero()[1]
            top_terms = sorted(
                [(feat_names[i], float(X_vec[0, i])) for i in nz_idx],
                key=lambda x: x[1],
                reverse=True,
            )[:8]
            if top_terms:
                st.markdown("**Fitur TF-IDF Dominan pada Teks:** " + ", ".join(f"`{t}` ({w:.2f})" for t, w in top_terms))

            with st.expander("Lihat Hasil Preprocessing & Stemming PySastrawi"):
                st.code(cleaned, language="text")
