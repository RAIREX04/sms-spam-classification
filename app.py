"""Antarmuka Streamlit. Jalankan dengan streamlit run app.py."""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from train_model import METRICS, MODEL, find_source, read_dataset

st.set_page_config(page_title="Smart SMS Spam Detector", page_icon="✉", layout="wide")
st.markdown("""<style>
.block-container {max-width:1180px;padding-top:3rem}
.hero {background:linear-gradient(115deg,#112e50,#1c507d);color:white;
       padding:clamp(1.3rem,4vw,3rem);border-radius:20px;margin-bottom:1.5rem}
.hero h1 {color:white;font-size:clamp(1.9rem,4vw,3.4rem);line-height:1.15;padding:0}
.hero p {color:#d4e8fa;max-width:42rem;margin:1rem 0 0;line-height:1.6}
[data-testid="stMetric"] {background:white;border:1px solid #d6e3f1;border-radius:16px;
                         padding:1rem 1.2rem;height:100%}
[data-testid="stSidebar"] {border-right:1px solid #d6e3f1}
</style>""", unsafe_allow_html=True)

NAMES = {"ham": "Non-Spam", "spam": "Spam"}
PAGES = ["Dashboard", "Klasifikasi SMS", "Dataset", "Evaluasi Model"]
EXAMPLES = {
    "Contoh promosi": "Congratulations! You have won a free cash prize. Call now to claim your reward!",
    "Contoh percakapan": "Are we still meeting at the library after class today?",
}


@st.cache_data(show_spinner=False)
def cached_dataset(path, modified):
    return read_dataset(path)


@st.cache_resource(show_spinner=False)
def cached_model(modified):
    return joblib.load(MODEL)


def dataset():
    path = find_source()
    return cached_dataset(path, path.stat().st_mtime_ns)


def number(value):
    return f"{value:,}".replace(",", ".")


def percent(value):
    return f"{100 * value:.2f}%".replace(".", ",")


def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def distribution(stats):
    counts = [stats["counts"][key] for key in NAMES]
    with st.container(border=True):
        st.subheader("Distribusi kategori SMS")
        if not sum(counts):
            st.info("Belum ada pesan bersih untuk ditampilkan.")
            return
        fig, ax = plt.subplots(figsize=(6, 2.5))
        wedges, _ = ax.pie(counts, colors=["#21496d", "#71b6e6"], startangle=90,
                           wedgeprops={"width": 0.28, "edgecolor": "white"})
        ax.text(0, 0, number(sum(counts)), ha="center", va="center",
                fontsize=17, color="#173756", weight="bold")
        labels = [f"{name}   {percent(count / sum(counts))}" for name, count in zip(NAMES.values(), counts)]
        ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        st.pyplot(fig)
        plt.close(fig)


def dashboard():
    st.markdown("""<div class="hero"><h1>Smart SMS Spam Detector</h1>
    <p>Klasifikasi pesan singkat menggunakan Multinomial Naive Bayes.
    Telusuri koleksi SMS, analisis sebuah pesan, dan lihat performa model pada data uji.</p>
    </div>""", unsafe_allow_html=True)
    _, stats = dataset()
    cards([("SMS setelah pembersihan", number(stats["clean"])),
           ("Non-Spam", number(stats["counts"]["ham"])), ("Spam", number(stats["counts"]["spam"]))])
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        distribution(stats)
    with right, st.container(border=True):
        st.subheader("Cara model membaca SMS")
        st.markdown("**1 · Pembobotan kata**")
        st.write("TF-IDF memberi bobot pada kata berdasarkan frekuensinya dalam pesan dan kelangkaannya di koleksi latih.")
        st.markdown("**2 · Penentuan kelas**")
        st.write("Multinomial Naive Bayes menggabungkan bobot kata dan pola tiap kelas untuk memilih Spam atau Non-Spam.")


def set_example(text):
    st.session_state.sms = text


def classify():
    st.title("Klasifikasi SMS")
    st.write("Ketik pesan atau pilih contoh berbahasa Inggris sesuai bahasa koleksi latih.")
    for col, (label, example) in zip(st.columns(2), EXAMPLES.items()):
        col.button(label, on_click=set_example, args=(example,))
    message = st.text_area("Isi SMS", key="sms", height=150, placeholder="Tempel pesan di sini…")
    ready = MODEL.is_file()
    if not ready:
        st.info("Model belum tersedia. Jalankan python train_model.py dari folder proyek.")
    if st.button("Analisis Pesan", type="primary", disabled=not ready):
        if not message.strip():
            st.warning("Isi pesan terlebih dahulu sebelum menjalankan analisis.")
            return
        model = cached_model(MODEL.stat().st_mtime_ns)
        probabilities = model.predict_proba([message.strip()])[0]
        idx = int(np.argmax(probabilities))
        label = model.classes_[idx]
        with st.container(border=True):
            st.subheader(f"Hasil analisis · {NAMES[label]}")
            st.write("Pesan menyerupai pola spam dalam data latih." if label == "spam"
                     else "Pesan menyerupai percakapan biasa dalam data latih.")
            cards([(f"Probabilitas {NAMES[k]}", percent(p)) for k, p in zip(model.classes_, probabilities)])
            st.caption("Probabilitas adalah estimasi model. Pesan dengan kosakata atau bahasa yang berbeda dapat salah diklasifikasikan.")


def explore():
    st.title("Dataset")
    st.write("SMS Spam Collection dari UCI Machine Learning Repository berisi pesan singkat berlabel ham (Non-Spam) dan spam.")
    df, stats = dataset()
    cards([("SMS asli", number(stats["raw"])), ("Duplikat dihapus", number(stats["duplicates"])),
           ("SMS bersih", number(stats["clean"]))])
    st.write(f"Label kosong: {stats['missing']['label']}. Pesan kosong: {stats['missing']['message']}. "
             f"Baris kosong yang dihapus: {stats['missing_rows']}. Encoding: {stats['encoding']}.")
    st.caption("Spasi tepi dirapikan. Untuk setiap pasangan label dan isi pesan yang sama, kemunculan pertama dipertahankan.")
    distribution(stats)
    st.subheader("Tabel SMS bersih")
    selected = st.selectbox("Filter kategori", ["Semua kategori", *NAMES.values()])
    table = df.assign(label=df.label.map(NAMES)).rename(columns={"label": "Kategori", "message": "Isi SMS"})
    if selected != "Semua kategori":
        table = table.loc[table.Kategori == selected]
    st.caption(f"{number(len(table))} pesan ditampilkan")
    st.dataframe(table, hide_index=True, width="stretch")


def evaluate():
    st.title("Evaluasi Model")
    if not METRICS.is_file():
        st.info("Evaluasi belum tersedia. Jalankan python train_model.py dari folder proyek.")
        return
    result = json.loads(METRICS.read_text(encoding="utf-8"))
    st.write(f"Pengujian pada {number(result['test_size'])} SMS terpisah dari {number(result['train_size'])} SMS latih. "
             "Precision, recall, dan F1-score berikut mengukur kelas spam.")
    cards([(name, percent(result[key])) for name, key in
           [("Accuracy", "accuracy"), ("Precision spam", "precision"), ("Recall spam", "recall"), ("F1-score spam", "f1")]])
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Confusion matrix")
        names = [NAMES[k] for k in result["labels"]]
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.heatmap(result["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    cbar=False, xticklabels=names, yticklabels=names, ax=ax)
        ax.set(xlabel="Prediksi", ylabel="Label aktual")
        st.pyplot(fig)
        plt.close(fig)
        (_, fp), (fn, tp) = result["confusion_matrix"]
        st.caption(f"{tp} spam terdeteksi, {fn} spam terlewat, dan {fp} pesan biasa ditandai spam.")
    with right, st.container(border=True):
        st.subheader("Membaca metrik")
        st.markdown("**Accuracy** — porsi seluruh SMS yang diprediksi benar.\n\n"
                    "**Precision spam** — porsi prediksi Spam yang benar-benar spam.\n\n"
                    "**Recall spam** — porsi spam aktual yang berhasil terdeteksi.\n\n"
                    "**F1-score spam** — rata-rata harmonik precision dan recall spam.")
    st.subheader("Laporan klasifikasi")
    report = pd.DataFrame({k: v for k, v in result["classification_report"].items() if isinstance(v, dict)}).T
    report["support"] = report["support"].astype(int)
    st.dataframe(report.rename(index={**NAMES, "macro avg": "Rata-rata makro", "weighted avg": "Rata-rata berbobot"})
                 .style.format({"precision": percent, "recall": percent, "f1-score": percent}), width="stretch")
    st.caption("Support menunjukkan jumlah SMS aktual. Rata-rata makro memberi bobot sama pada tiap kelas, sedangkan rata-rata berbobot menggunakan jumlah SMS tiap kelas.")


with st.sidebar:
    st.header("✉  Smart SMS")
    page = st.radio("Navigasi", PAGES)

try:
    [dashboard, classify, explore, evaluate][PAGES.index(page)]()
except (OSError, ValueError) as error:
    st.error(str(error))
