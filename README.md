# MangroveWatch Indonesia

Sistem pemantauan dan klasifikasi berita ekosistem mangrove berbahasa Indonesia menggunakan Supervised NLP (TF-IDF Unigram-Bigram + Calibrated Linear SVM) dengan antarmuka Web Dashboard Streamlit.

## Struktur Proyek
- `scripts/scrape_news.py`: Web scraper portal berita daring (Antara News & Detik.com).
- `scripts/train.py`: Preprocessing teks (Regex, Stopword Removal, PySastrawi), ekstraksi fitur TF-IDF, pelatihan & evaluasi Linear SVM vs Multinomial Naive Bayes, serta penyimpanan model `.pkl`.
- `app.py`: Aplikasi Web Dashboard interaktif (Streamlit).
- `data/`: Korpus berita mentah (`raw_news.csv`) dan terkurasi (`labeled_news.csv`).
- `models/`: Model terlatih (`mangrove_pipeline.pkl`), metrik evaluasi (`metrics.json`), dan `confusion_matrix.png`.

## Cara Menjalankan (Instruction Manual)
1. Buat virtual environment & install dependensi:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Jalankan scraper (opsional jika ingin memperbarui dataset):
   ```bash
   python scripts/scrape_news.py
   ```
3. Latih dan evaluasi model AI:
   ```bash
   python scripts/train.py
   ```
4. Jalankan Web Dashboard:
   ```bash
   streamlit run app.py
   ```
