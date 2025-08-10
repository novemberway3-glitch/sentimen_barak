import streamlit as st
import subprocess
import pandas as pd
import os
import re
import glob
import pickle
import torch
import tempfile
import gdown
from transformers import AutoTokenizer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.title("Twitter Keyword Scraper & Sentiment Analysis")

# Token Twitter
twitter_auth_token = "a2f1685ce71dc7af5dc850b9f8b2534a785cba61"

keyword = st.text_input("Masukkan Keyword Pencarian")
limit = st.number_input("Limit jumlah tweet", min_value=10, max_value=1000, value=100, step=10)

output_folder = "tweets-data"
os.makedirs(output_folder, exist_ok=True)
filename = None

# Tools & Stopwords
factory = StemmerFactory()
stemmer = factory.create_stemmer()
stop_words = set([
    'yang', 'dan', 'di', 'ke', 'dari', 'ini', 'itu', 'untuk', 'dengan', 'pada', 'juga', 'karena',
    'ada', 'tidak', 'sudah', 'saja', 'lebih', 'akan', 'bagi', 'para', 'sebagai', 'oleh',
    'tentang', 'maka', 'atau', 'jadi', 'namun'
])

# Preprocessing
def clean_text(text):
    text = re.sub(r"http\S+|www\S+|pic.twitter\S+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    return text.lower().strip()

def remove_stopwords(text):
    return " ".join([word for word in text.split() if word not in stop_words])

def tokenize_text(text):
    return text.split()

# Kata/frasa kunci yang diizinkan
allowed_keywords = [
    "barak militer",
    "anak nakal barak militer",
    "barak anak nakal",
    ""
]

def filter_by_keywords(text):
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in allowed_keywords)

# ==============================
# Load Model & Tokenizer dari Google Drive
# ==============================
@st.cache_resource
def load_model_and_tokenizer():
    try:
        # Ganti file_id dengan ID dari link Google Drive kamu
        # Contoh link: https://drive.google.com/file/d/FILE_ID/view?usp=sharing
        file_id = "1xiww2ex8Mnaa-WrVQYZpd4MEg04aWRKs"
        drive_url = f"https://drive.google.com/uc?id={file_id}"

        # Simpan sementara di folder temp
        temp_path = os.path.join(tempfile.gettempdir(), "model_temp.pkl")

        if not os.path.exists(temp_path):
            with st.spinner("Mengunduh model dari Google Drive..."):
                gdown.download(drive_url, temp_path, quiet=False)

        # Load model pkl
        with open(temp_path, "rb") as f:
            model = pickle.load(f)

        # Tokenizer tetap ambil dari HuggingFace
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

        return model, tokenizer

    except Exception as e:
        st.error(f"Gagal memuat model dari Google Drive: {e}")
        return None, None

model, tokenizer = load_model_and_tokenizer()

# ==============================
# Prediksi Sentimen
# ==============================
def predict_sentiment_local(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.argmax(outputs.logits, dim=1)
        label_map = {0: "Negatif", 1: "Positif", 2: "Netral"}
        return [label_map[pred.item()] for pred in predictions]

# ==============================
# Ambil Data dari Twitter
# ==============================
if st.button("Ambil Data dari Twitter"):
    if not keyword:
        st.warning("Mohon masukkan keyword terlebih dahulu.")
    else:
        command = [
            "tweet-harvest",
            "-o", output_folder,
            "-s", keyword,
            "--tab", "LATEST",
            "-l", str(limit),
            "--token", twitter_auth_token
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, shell=True)
            if result.returncode == 0:
                csv_files = glob.glob(os.path.join(output_folder, "*.csv"))
                if csv_files:
                    filename = max(csv_files, key=os.path.getctime)
                else:
                    st.error("CSV tidak ditemukan.")
            else:
                st.error(f"Error saat mengambil data:\n{result.stderr}")
        except Exception as e:
            st.error(f"Terjadi error:\n{str(e)}")

# ==============================
# Cek file terbaru
# ==============================
if filename is None:
    csv_files = glob.glob(os.path.join(output_folder, "*.csv"))
    if csv_files:
        filename = max(csv_files, key=os.path.getctime)

# ==============================
# Analisis
# ==============================
if filename and os.path.exists(filename):
    df = pd.read_csv(filename)

    df = df[df.apply(lambda row: filter_by_keywords(" ".join(map(str, row.values))), axis=1)]

    if df.empty:
        st.warning("Tidak ditemukan tweet yang mengandung kata/frasa kunci yang diizinkan.")
    else:
        st.subheader("Data Mentah (Contoh 5 baris)")
        st.dataframe(df.head())

        text_columns = [col for col in df.columns if df[col].dtype == 'object' and df[col].str.len().mean() > 10]

        if text_columns:
            selected_col = st.selectbox("Pilih kolom teks yang ingin dianalisis:", text_columns)

            if st.button("Analisis Data"):
                with st.spinner("Sedang memproses..."):
                    df["clean_text"] = df[selected_col].apply(clean_text)
                    st.subheader("Langkah 1: Text Cleaning")
                    st.dataframe(df[[selected_col, "clean_text"]])

                    df["no_stopwords"] = df["clean_text"].apply(remove_stopwords)
                    st.subheader("Langkah 2: Stopwords Removal")
                    st.dataframe(df[["clean_text", "no_stopwords"]])

                    df["tokenized"] = df["no_stopwords"].apply(tokenize_text)
                    st.subheader("Langkah 3: Tokenisasi")
                    st.dataframe(df[["no_stopwords", "tokenized"]])

                    df["stemmed"] = df["tokenized"].apply(lambda tokens: " ".join([stemmer.stem(word) for word in tokens]))
                    st.subheader("Langkah 4: Stemming")
                    st.dataframe(df[["tokenized", "stemmed"]])

                    # Prediksi sentimen
                    df["sentiment"] = predict_sentiment_local(df["stemmed"].tolist())

                    st.subheader("Visualisasi Sentimen")
                    sentiment_counts = df["sentiment"].value_counts().reset_index()
                    sentiment_counts.columns = ["sentiment", "count"]
                    fig = px.pie(
                        sentiment_counts,
                        values="count",
                        names="sentiment",
                        title="Distribusi Sentimen",
                        hole=0.3,
                    )
                    fig.update_traces(
                        pull=[0.1 if i == sentiment_counts["count"].idxmax() else 0 for i in range(len(sentiment_counts))],
                        textinfo="percent+label"
                    )
                    st.plotly_chart(fig)

                    st.subheader("Visualisasi Hasil")
                    for label in df["sentiment"].unique():
                        st.markdown(f"#### WordCloud: {label}")
                        label_text = " ".join(df[df["sentiment"] == label]["stemmed"])
                        if label_text.strip():
                            wordcloud = WordCloud(
                                width=800,
                                height=400,
                                background_color="white",
                                max_words=100,
                                colormap="viridis"
                            ).generate(label_text)

                            fig_wc, ax = plt.subplots(figsize=(10, 5))
                            ax.imshow(wordcloud, interpolation="bilinear")
                            ax.axis("off")
                            st.pyplot(fig_wc)
                        else:
                            st.info(f"Tidak ada kata untuk label {label}.")

                    st.subheader("Langkah 5: Prediksi Sentimen")
                    st.dataframe(df[["stemmed", "sentiment"]])

                    st.download_button("Download Hasil Sentimen", df.to_csv(index=False), "hasil_sentimen.csv", "text/csv")
        else:
            st.warning("Tidak ditemukan kolom teks yang valid.")
else:
    st.info("Belum ada data yang tersedia.")
