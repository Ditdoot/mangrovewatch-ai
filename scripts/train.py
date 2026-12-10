import json
import os
import pickle
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RAW_CSV = "/root/projects/mangrovewatch/data/raw_news.csv"
LABELED_CSV = "/root/projects/mangrovewatch/data/labeled_news.csv"
MODELS_DIR = "/root/projects/mangrovewatch/models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Indonesian provinces / regions for geographic extraction
REGIONS = [
    "Aceh", "Sumatera Utara", "Sumatera Barat", "Riau", "Kepulauan Riau", "Jambi",
    "Sumatera Selatan", "Bangka Belitung", "Bengkulu", "Lampung", "Banten",
    "Jakarta", "Jawa Barat", "Jawa Tengah", "Yogyakarta", "Jawa Timur",
    "Bali", "Nusa Tenggara Barat", "NTB", "Nusa Tenggara Timur", "NTT",
    "Kalimantan Barat", "Kalimantan Tengah", "Kalimantan Selatan", "Kalimantan Timur",
    "Kalimantan Utara", "Sulawesi Utara", "Sulawesi Tengah", "Sulawesi Selatan",
    "Sulawesi Tenggara", "Gorontalo", "Sulawesi Barat", "Maluku", "Maluku Utara",
    "Papua", "Papua Barat", "Demak", "Bekasi", "Surabaya", "Makassar", "Batam",
    "Bintan", "Tarakan", "Balikpapan", "Semarang", "Indramayu", "Karawang", "Nusantara",
]

THREAT_KW = [
    "rusak", "kerusakan", "perusakan", "penebangan", "tebang", "alih fungsi",
    "limbah", "tercemar", "pencemaran", "abrasi", "kritis", "terancam",
    "babat", "dibabat", "tambak ilegal", "reklamasi", "mati", "kriminal",
    "tersangka", "pidana", "gugat", "hancur", "hilang", "kebakaran", "terbakar",
    "sampah", "ilegal", "tumpahan minyak", "tergerus", "ancaman", "dirusak",
    "eksploitasi", "terkikis", "korupsi", "sengketa",
]

RESTOR_KW = [
    "tanam", "menanam", "penanaman", "restorasi", "rehabilitasi", "bibit",
    "konservasi", "lestari", "pelestarian", "melestarikan", "menjaga", "jaga",
    "hijaukan", "penghijauan", "reboisasi", "pulih", "pemulihan", "selamatkan",
    "penyelamatan", "edukasi", "penghargaan", "budidaya", "pemberdayaan", "hijau",
]

# Fast cached Sastrawi stemmer
_stemmer = StemmerFactory().create_stemmer()
_stopwords = set(StopWordRemoverFactory().get_stop_words())
_stopwords.update({"antara", "detik", "detikcom", "cnn", "indonesia", "jakarta", "com", "baca", "juga"})
_stem_cache = {}


def stem_word(w):
    if w not in _stem_cache:
        _stem_cache[w] = _stemmer.stem(w)
    return _stem_cache[w]


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 2 and t not in _stopwords]
    stemmed = [stem_word(t) for t in tokens]
    return " ".join(stemmed)


def extract_region(text):
    low = str(text).lower()
    for reg in REGIONS:
        if reg.lower() in low:
            return reg
    return "Nasional / Lainnya"


def assign_ground_truth(df):
    rows = []
    for _, row in df.iterrows():
        title = str(row["title"]).lower()
        summary = str(row["summary"]).lower()
        ts = sum(2 if k in title else 1 for k in THREAT_KW if k in (title + " " + summary))
        rs = sum(2 if k in title else 1 for k in RESTOR_KW if k in (title + " " + summary))
        # Keep clear, unambiguous articles for clean ground-truth corpus
        if ts >= 2 and ts > rs:
            label = 1  # Ancaman / Degradasi
        elif rs >= 2 and rs > ts:
            label = 0  # Restorasi / Pemulihan
        else:
            continue
        r = row.to_dict()
        r["label"] = label
        r["label_name"] = "Ancaman / Degradasi" if label == 1 else "Restorasi / Pemulihan"
        r["region"] = extract_region(row["text"])
        r["model_input"] = f"{row['title']} {row['title']} {row['summary']} {str(row['text'])[:900]}"
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    raw = pd.read_csv(RAW_CSV)
    print(f"Raw articles: {len(raw)}")
    df = assign_ground_truth(raw)
    print(f"Curated labeled corpus: {len(df)} | Class counts: {df['label'].value_counts().to_dict()}")
    print("Portal breakdown:", df["portal"].value_counts().to_dict())

    print("Running PySastrawi preprocessing...")
    df["clean_text"] = df["model_input"].apply(preprocess_text)
    df.to_csv(LABELED_CSV, index=False, encoding="utf-8")

    X = df["clean_text"].astype(str).tolist()
    y = df["label"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # 1. Multinomial Naive Bayes (Baseline)
    mnb_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.85)),
        ("clf", MultinomialNB(alpha=0.5)),
    ])
    mnb_pipe.fit(X_train, y_train)
    y_pred_mnb = mnb_pipe.predict(X_test)

    # 2. Linear SVM with GridSearchCV on training fold
    svm_search_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.85)),
        ("clf", LinearSVC(class_weight="balanced", random_state=42, max_iter=5000)),
    ])
    grid = GridSearchCV(
        svm_search_pipe,
        param_grid={"clf__C": [0.25, 0.5, 1.0, 2.0, 5.0]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1",
        n_jobs=1,
    )
    grid.fit(X_train, y_train)
    best_c = grid.best_params_["clf__C"]
    print(f"Best LinearSVC C = {best_c} (CV F1 = {grid.best_score_:.4f})")

    # Calibrated LinearSVC for confidence probabilities in dashboard
    svm_calibrated = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.85)),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=best_c, class_weight="balanced", random_state=42, max_iter=5000),
            cv=5,
        )),
    ])
    svm_calibrated.fit(X_train, y_train)
    y_pred_svm = svm_calibrated.predict(X_test)

    # 5-fold CV on full curated dataset for LinearSVC
    cv_scores = cross_val_score(grid.best_estimator_, X, y, cv=5, scoring="accuracy")

    def calc_metrics(yt, yp):
        return {
            "accuracy": round(float(accuracy_score(yt, yp)) * 100, 2),
            "precision_threat": round(float(precision_score(yt, yp, pos_label=1, zero_division=0)) * 100, 2),
            "recall_threat": round(float(recall_score(yt, yp, pos_label=1, zero_division=0)) * 100, 2),
            "f1_threat": round(float(f1_score(yt, yp, pos_label=1, zero_division=0)) * 100, 2),
            "precision_macro": round(float(precision_score(yt, yp, average="macro", zero_division=0)) * 100, 2),
            "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)) * 100, 2),
        }

    mnb_metrics = calc_metrics(y_test, y_pred_mnb)
    svm_metrics = calc_metrics(y_test, y_pred_svm)
    cm = confusion_matrix(y_test, y_pred_svm).tolist()

    print("\n=== MNB Metrics (Test Set) ===")
    print(mnb_metrics)
    print("\n=== Linear SVM Metrics (Test Set) ===")
    print(svm_metrics)
    print("Confusion Matrix [[TN, FP], [FN, TP]]:", cm)
    print(f"5-Fold CV Accuracy (Linear SVM): {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")

    # Save models & metrics
    with open(os.path.join(MODELS_DIR, "mangrove_pipeline.pkl"), "wb") as f:
        pickle.dump(svm_calibrated, f)
    with open(os.path.join(MODELS_DIR, "mnb_pipeline.pkl"), "wb") as f:
        pickle.dump(mnb_pipe, f)

    summary = {
        "total_raw_scraped": int(len(raw)),
        "total_curated": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_distribution": {
            "Restorasi (0)": int((y == 0).sum()),
            "Ancaman (1)": int((y == 1).sum()),
        },
        "portals": df["portal"].value_counts().to_dict(),
        "best_svm_C": best_c,
        "cv_5fold_accuracy": round(float(cv_scores.mean()) * 100, 2),
        "mnb": mnb_metrics,
        "svm": svm_metrics,
        "confusion_matrix": {"tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1]},
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Restorasi (0)", "Ancaman (1)"], fontsize=10)
    ax.set_yticklabels(["Restorasi (0)", "Ancaman (1)"], fontsize=10)
    ax.set_xlabel("Prediksi Model", fontsize=10, fontweight="bold")
    ax.set_ylabel("Label Aktual", fontsize=10, fontweight="bold")
    ax.set_title(f"Confusion Matrix - Linear SVM (Acc: {svm_metrics['accuracy']}%)", fontsize=11, fontweight="bold")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i][j] > max(cm[0][0], cm[1][1]) * 0.5 else "black"
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"))
    plt.close()


if __name__ == "__main__":
    main()
