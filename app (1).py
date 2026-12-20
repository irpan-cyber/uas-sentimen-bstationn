import os
import re
from collections import Counter
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

st.set_page_config(page_title="Analisis Sentimen Bstation", layout="wide")
st.title("Analisis sentimen ulasan Bstation")
st.caption("K-Means (tahap 1) → CNN (tahap 2), dari input dataset sampai visualisasi")

# ---------------------------------------------------------------- preprocessing
SLANG = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "tdk": "tidak", "g": "tidak", "yg": "yang", "bgt": "banget", "bngt": "banget",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "krn": "karena", "karna": "karena",
    "dgn": "dengan", "utk": "untuk", "bgs": "bagus", "mantul": "mantap", "jlk": "jelek",
    "jelekk": "jelek", "vidio": "video", "knp": "kenapa", "tp": "tapi", "jd": "jadi",
    "dr": "dari", "sy": "saya", "bs": "bisa", "blm": "belum", "lg": "lagi",
    "hrs": "harus", "apk": "aplikasi", "app": "aplikasi", "aplikasinya": "aplikasi",
    "trims": "terima kasih", "makasih": "terima kasih", "thx": "terima kasih",
    "thanks": "terima kasih", "min": "admin", "kok": "", "dong": "", "sih": "", "nih": "",
    "deh": "", "lah": "", "kah": "", "nya": "", "bilibili": "bstation",
}
# kata negasi sengaja TIDAK dimasukkan (tidak, bukan, jangan, belum) karena penting untuk sentimen
STOPWORDS = set("""
yang di ke dari dan atau untuk dengan pada ini itu juga ada adalah saya aku kamu kita kami
mereka dia nya lah kah pun saja sudah akan oleh dalam agar supaya sebagai para bagi hanya
sama seperti jadi bisa dapat banyak lebih sangat se ya yah nah lalu terus kalau kalo jika
karena tapi tetapi namun
""".split())


@st.cache_resource
def get_stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=None)
def stem_word(w):
    return get_stemmer().stem(w)


def clean_text(text, stem=False):
    t = str(text).lower()
    t = re.sub(r"http\S+|www\.\S+|@\w+|#\w+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)          # buang angka, tanda baca, emoji
    t = re.sub(r"(.)\1{2,}", r"\1", t)        # mantaaap -> mantap
    words = []
    for w in t.split():
        w = SLANG.get(w, w)
        for x in w.split():
            if x and x not in STOPWORDS and len(x) > 1:
                words.append(stem_word(x) if stem else x)
    return " ".join(words)


def sentiment_from_score(s):
    return "Negatif" if s <= 2 else ("Netral" if s == 3 else "Positif")


def fig_to_st(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------- state & data
FILE_BARU = "dataset_terbaru.csv"      # hasil scraping, disimpan di server
FILE_BAWAAN = "dataset_bstation.csv"   # dataset di repository GitHub

if "df" not in st.session_state:
    if os.path.exists(FILE_BARU):
        st.session_state.df = pd.read_csv(FILE_BARU)
        st.session_state.sumber = f"{FILE_BARU} (hasil scraping tersimpan di server)"
    elif os.path.exists(FILE_BAWAAN):
        st.session_state.df = pd.read_csv(FILE_BAWAAN)
        st.session_state.sumber = f"{FILE_BAWAAN} (bawaan repo)"

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1. Dataset", "2. Preprocessing", "3. K-Means", "4. CNN", "5. Coba kalimat"]
)

# ================================================================ 1. DATASET
with tab1:
    up = st.file_uploader("Unggah CSV (kolom: content, score)", type="csv")
    if up is not None:
        d = pd.read_csv(up)
        if {"content", "score"} <= set(d.columns):
            st.session_state.df = d
            st.session_state.sumber = f"upload: {up.name}"
            for k in ("clean_df", "km", "cnn"):
                st.session_state.pop(k, None)
        else:
            st.error("CSV harus punya kolom content dan score.")

    st.markdown("**Atau ambil dari Google Play**")
    c1, c2, c3 = st.columns([3, 1, 1])
    app_id = c1.text_input("APP_ID Bstation (bagian setelah id= di URL Google Play)", "com.bstar.intl")
    jumlah = c2.number_input("Jumlah", 500, 10000, 3000, 500)
    c3.write("")
    c3.write("")
    if c3.button("Ambil ulasan"):
        if not app_id.strip():
            st.warning("Isi APP_ID dulu.")
        else:
            try:
                from google_play_scraper import Sort, reviews
                with st.spinner("Mengambil ulasan..."):
                    hasil, _ = reviews(app_id.strip(), lang="id", country="id",
                                       sort=Sort.NEWEST, count=int(jumlah))
                d = (pd.DataFrame(hasil).dropna(subset=["content"])
                     .drop_duplicates(subset="content")[["content", "score", "at"]])
                st.session_state.df = d
                st.session_state.sumber = f"Google Play: {app_id.strip()}"
                try:
                    d.to_csv(FILE_BARU, index=False)
                    st.toast("Hasil disimpan di server. Unduh CSV-nya untuk simpanan permanen.")
                except Exception:
                    st.warning("Tidak bisa menyimpan di server, gunakan tombol Unduh CSV.")
                for k in ("clean_df", "km", "cnn"):
                    st.session_state.pop(k, None)
            except Exception as e:
                st.error(f"Gagal mengambil ulasan: {e}")

    if "df" in st.session_state:
        df = st.session_state.df
        st.caption(f"Sumber: {st.session_state.sumber}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah data", len(df))
        m2.metric("Bintang 1-2", f"{(df['score'] <= 2).mean():.0%}")
        m3.metric("Bintang 5", f"{(df['score'] == 5).mean():.0%}")
        d1, d2, _ = st.columns([1, 1.3, 3])
        d1.download_button("Unduh CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="dataset_bstation.csv", mime="text/csv")
        if d2.button("Kembali ke dataset bawaan") and os.path.exists(FILE_BAWAAN):
            if os.path.exists(FILE_BARU):
                os.remove(FILE_BARU)
            st.session_state.df = pd.read_csv(FILE_BAWAAN)
            st.session_state.sumber = f"{FILE_BAWAAN} (bawaan repo)"
            for k in ("clean_df", "km", "cnn"):
                st.session_state.pop(k, None)
            st.rerun()
        fig, ax = plt.subplots(figsize=(5, 2.5))
        df["score"].value_counts().sort_index().plot.bar(ax=ax, color="#4c78a8")
        ax.set_xlabel("Bintang")
        ax.set_ylabel("Jumlah")
        ax.set_title("Distribusi rating")
        fig_to_st(fig)
        st.dataframe(df.head(50), width="stretch")
    else:
        st.info("Belum ada dataset. Unggah CSV atau ambil dari Google Play.")

# ================================================================ 2. PREPROCESSING
with tab2:
    if "df" not in st.session_state:
        st.info("Siapkan dataset di tab 1.")
    else:
        stem = st.checkbox("Stemming Sastrawi (lebih bersih, tapi lebih lama)", value=False)
        if st.button("Jalankan preprocessing"):
            d = st.session_state.df.copy()
            with st.spinner("Membersihkan teks..."):
                d["clean"] = d["content"].apply(lambda x: clean_text(x, stem))
            d = d[d["clean"].str.strip() != ""].reset_index(drop=True)
            d["sentimen"] = d["score"].apply(sentiment_from_score)
            st.session_state.clean_df = d
            for k in ("km", "cnn"):
                st.session_state.pop(k, None)

        if "clean_df" in st.session_state:
            d = st.session_state.clean_df
            st.success(f"Selesai. {len(d)} ulasan siap diproses (ulasan yang kosong setelah dibersihkan dibuang).")
            st.markdown("**Sebelum vs sesudah**")
            st.dataframe(d[["content", "clean", "score"]].head(15), width="stretch")
            top = Counter(" ".join(d["clean"]).split()).most_common(20)
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh([w for w, _ in top][::-1], [c for _, c in top][::-1], color="#59a14f")
            ax.set_title("20 kata paling sering")
            fig_to_st(fig)
            st.write("Distribusi label dari rating (1-2 Negatif, 3 Netral, 4-5 Positif):")
            st.bar_chart(d["sentimen"].value_counts())

# ================================================================ 3. K-MEANS
with tab3:
    if "clean_df" not in st.session_state:
        st.info("Jalankan preprocessing di tab 2.")
    else:
        d = st.session_state.clean_df
        k = st.slider("Jumlah cluster (k)", 2, 6, 3)
        if st.button("Jalankan K-Means"):
            with st.spinner("Menghitung TF-IDF dan K-Means..."):
                vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
                X = vec.fit_transform(d["clean"])
                sil = {}
                for kk in range(2, 7):
                    lab = KMeans(kk, n_init=10, random_state=42).fit_predict(X)
                    sil[kk] = silhouette_score(X, lab, sample_size=min(2000, X.shape[0]), random_state=42)
                km = KMeans(k, n_init=10, random_state=42).fit(X)
                xy = TruncatedSVD(2, random_state=42).fit_transform(X)
            st.session_state.km = dict(vec=vec, model=km, labels=km.labels_, xy=xy, sil=sil, k=k)

        if "km" in st.session_state:
            r = st.session_state.km
            d = d.assign(cluster=r["labels"])
            st.markdown(f"**Silhouette k={r['k']}: {r['sil'][r['k']]:.3f}**")
            fig, axs = plt.subplots(1, 2, figsize=(11, 4))
            axs[0].plot(list(r["sil"]), list(r["sil"].values()), marker="o")
            axs[0].set_title("Silhouette score per k")
            axs[0].set_xlabel("k")
            sc = axs[1].scatter(r["xy"][:, 0], r["xy"][:, 1], c=r["labels"], cmap="tab10", s=8, alpha=0.6)
            axs[1].set_title("Sebaran cluster (SVD 2D)")
            axs[1].legend(*sc.legend_elements(), title="Cluster")
            fig_to_st(fig)

            terms = np.array(r["vec"].get_feature_names_out())
            order = r["model"].cluster_centers_.argsort()[:, ::-1]
            ringkas = []
            for i in range(r["k"]):
                sub = d[d["cluster"] == i]
                ringkas.append({
                    "Cluster": i, "Jumlah": len(sub),
                    "Rata-rata bintang": round(sub["score"].mean(), 2),
                    "Kata dominan": ", ".join(terms[order[i, :8]]),
                })
            st.dataframe(pd.DataFrame(ringkas), width="stretch", hide_index=True)
            st.markdown("**Cluster vs sentimen dari rating**")
            st.dataframe(pd.crosstab(d["cluster"], d["sentimen"]), width="stretch")
            st.markdown("**Contoh ulasan per cluster**")
            for i in range(r["k"]):
                with st.expander(f"Cluster {i}"):
                    sub = d[d["cluster"] == i]
                    st.write(sub["content"].sample(min(5, len(sub)), random_state=1).tolist())

# ================================================================ 4. CNN
with tab4:
    if "clean_df" not in st.session_state:
        st.info("Jalankan preprocessing di tab 2.")
    else:
        d = st.session_state.clean_df.copy()
        opsi = ["Rating bintang (Negatif/Netral/Positif)"]
        if "km" in st.session_state:
            opsi.append("Hasil cluster K-Means")
        sumber_label = st.radio("Sumber label kelas", opsi)
        c1, c2, c3 = st.columns(3)
        epochs = c1.slider("Epoch", 3, 30, 10)
        max_len = c2.slider("Panjang maksimum kata", 20, 80, 40)
        dua_kelas = c3.checkbox("Buang bintang 3 (2 kelas)", value=False,
                                disabled=sumber_label != opsi[0])

        if st.button("Latih CNN"):
            import tensorflow as tf
            from tensorflow.keras import layers, models
            tf.keras.utils.set_random_seed(42)

            if sumber_label == opsi[0]:
                d["label"] = d["sentimen"]
                if dua_kelas:
                    d = d[d["label"] != "Netral"]
            else:
                d["label"] = ["Cluster " + str(c) for c in st.session_state.km["labels"]]
            nama = sorted(d["label"].unique())
            idx = {n: i for i, n in enumerate(nama)}
            y = d["label"].map(idx).to_numpy()

            tr_txt, te_txt, ytr, yte = train_test_split(
                d["clean"].to_numpy(dtype=object), y, test_size=0.2, stratify=y, random_state=42)
            vocab = {w: i + 2 for i, (w, _) in enumerate(
                Counter(" ".join(tr_txt).split()).most_common(8000))}

            def encode(texts):
                out = np.zeros((len(texts), max_len), dtype="int32")
                for i, t in enumerate(texts):
                    ids = [vocab.get(w, 1) for w in t.split()][:max_len]
                    out[i, :len(ids)] = ids
                return out

            Xtr, Xte = encode(tr_txt), encode(te_txt)
            cw = dict(enumerate(compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)))

            model = models.Sequential([
                layers.Input((max_len,)),
                layers.Embedding(len(vocab) + 2, 64),
                layers.Conv1D(128, 5, activation="relu"),
                layers.GlobalMaxPooling1D(),
                layers.Dropout(0.5),
                layers.Dense(64, activation="relu"),
                layers.Dense(len(nama), activation="softmax"),
            ])
            model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
            with st.spinner("Melatih model..."):
                h = model.fit(Xtr, ytr, validation_split=0.1, epochs=epochs, batch_size=32,
                              class_weight=cw, verbose=0)
            pred = model.predict(Xte, verbose=0).argmax(1)
            st.session_state.cnn = dict(
                model=model, vocab=vocab, max_len=max_len, nama=nama, hist=h.history,
                yte=yte, pred=pred,
                report=classification_report(yte, pred, target_names=nama, output_dict=True,
                                             zero_division=0),
                cm=confusion_matrix(yte, pred),
            )

        if "cnn" in st.session_state:
            r = st.session_state.cnn
            st.metric("Akurasi data uji", f"{r['report']['accuracy']:.1%}")
            fig, axs = plt.subplots(1, 3, figsize=(15, 4))
            axs[0].plot(r["hist"]["accuracy"], label="train")
            axs[0].plot(r["hist"]["val_accuracy"], label="validasi")
            axs[0].set_title("Akurasi")
            axs[0].legend()
            axs[1].plot(r["hist"]["loss"], label="train")
            axs[1].plot(r["hist"]["val_loss"], label="validasi")
            axs[1].set_title("Loss")
            axs[1].legend()
            axs[2].imshow(r["cm"], cmap="Blues")
            axs[2].set_xticks(range(len(r["nama"])), r["nama"])
            axs[2].set_yticks(range(len(r["nama"])), r["nama"])
            axs[2].set_xlabel("Prediksi")
            axs[2].set_ylabel("Aktual")
            axs[2].set_title("Confusion matrix")
            for i in range(len(r["nama"])):
                for j in range(len(r["nama"])):
                    axs[2].text(j, i, r["cm"][i, j], ha="center", va="center")
            fig_to_st(fig)
            rep = pd.DataFrame(r["report"]).T.round(3)
            st.dataframe(rep, width="stretch")

# ================================================================ 5. COBA KALIMAT
with tab5:
    if "cnn" not in st.session_state:
        st.info("Latih CNN di tab 4 dulu.")
    else:
        r = st.session_state.cnn
        kalimat = st.text_area("Tulis ulasan", "aplikasinya bagus banget, tapi iklannya terlalu banyak")
        if st.button("Prediksi"):
            bersih = clean_text(kalimat)
            if not bersih:
                st.warning("Kalimat kosong setelah dibersihkan, coba kalimat lain.")
            else:
                ids = [r["vocab"].get(w, 1) for w in bersih.split()][:r["max_len"]]
                x = np.zeros((1, r["max_len"]), dtype="int32")
                x[0, :len(ids)] = ids
                p = r["model"].predict(x, verbose=0)[0]
                st.success(f"Prediksi: **{r['nama'][int(p.argmax())]}** ({p.max():.0%})")
                st.caption(f"Teks setelah dibersihkan: {bersih}")
                st.bar_chart(pd.Series(p, index=r["nama"]))
                if "km" in st.session_state:
                    km = st.session_state.km
                    c = km["model"].predict(km["vec"].transform([bersih]))[0]
                    st.caption(f"Cluster K-Means terdekat: {c}")
