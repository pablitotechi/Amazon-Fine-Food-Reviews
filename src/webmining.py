"""
webmining.py — Módulo de Web Mining.
Incluye: scraping de reseñas reales (Books to Scrape),
análisis NLP sobre el corpus local (Reviews.csv) y
comparación entre datos web vs. dataset.

BCD-7213 · Universidad LEAD · I Cuatrimestre 2026
"""

import re
import time
import requests
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
from collections import Counter
from urllib.parse import urljoin

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import ssl

import streamlit as st

# ── Descarga silenciosa de recursos NLTK ─────────────────────────────────────
def _ensure_nltk():
    """Descarga automáticamente los recursos de NLTK necesarios."""
    try:
        ssl._create_default_https_context = ssl._create_unverified_context
    except:
        pass
    
    resources_corpora = ["stopwords"]
    resources_tokenizers = ["punkt"]
    
    for resource in resources_corpora:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
    
    for resource in resources_tokenizers:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except (LookupError, OSError):
            nltk.download(resource, quiet=True)

_ensure_nltk()


# ═══════════════════════════════════════════════════════════════
# 1. SCRAPING — Books to Scrape (sitio público de práctica)
# ═══════════════════════════════════════════════════════════════

BASE_URL = "https://books.toscrape.com/"

GENRE_MAP = {
    "Mystery":         "catalogue/category/books/mystery_3/index.html",
    "Science Fiction": "catalogue/category/books/science-fiction_16/index.html",
    "Romance":         "catalogue/category/books/romance_8/index.html",
    "History":         "catalogue/category/books/history_32/index.html",
    "Travel":          "catalogue/category/books/travel_2/index.html",
}

RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}


def scrape_books(genre: str = "Mystery", max_pages: int = 3) -> pd.DataFrame:
    """
    Extrae libros de Books to Scrape para el género dado.
    Retorna DataFrame con: title, price, rating, availability, genre, url.
    """
    path = GENRE_MAP.get(genre, GENRE_MAP["Mystery"])
    url  = urljoin(BASE_URL, path)
    records = []
    headers = {"User-Agent": "Mozilla/5.0 (educational scraper)"}

    for page in range(max_pages):
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
        except Exception as e:
            st.warning(f"No se pudo acceder a la página {page+1}: {e}")
            break

        soup = BeautifulSoup(resp.text, "html.parser")

        for article in soup.select("article.product_pod"):
            title  = article.h3.a["title"]
            price  = float(article.select_one("p.price_color").text.strip()
                           .replace("£", "").replace("Â", ""))
            rating_cls = article.p["class"][1]
            rating = RATING_MAP.get(rating_cls, 0)
            avail  = article.select_one("p.availability").text.strip()
            link   = urljoin(BASE_URL + "catalogue/",
                             article.h3.a["href"].replace("../../", ""))
            records.append({
                "title": title, "price": price,
                "rating": rating, "availability": avail,
                "genre": genre, "url": link,
            })

        # Siguiente página
        next_btn = soup.select_one("li.next a")
        if next_btn:
            url = urljoin(url, next_btn["href"])
            time.sleep(0.4)
        else:
            break

    return pd.DataFrame(records)


def scrape_book_description(url: str) -> str:
    """Extrae la descripción de un libro individual."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (educational scraper)"}
        resp = requests.get(url, headers=headers, timeout=8)
        soup = BeautifulSoup(resp.text, "html.parser")
        desc = soup.select_one("article.product_page p")
        return desc.text.strip() if desc else ""
    except Exception:
        return ""


def scrape_multiple_genres(genres: list, max_pages: int = 2) -> pd.DataFrame:
    """Scraping de varios géneros y concatenación."""
    frames = []
    for g in genres:
        df = scrape_books(g, max_pages)
        frames.append(df)
        time.sleep(0.3)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════
# 2. ANÁLISIS NLP sobre corpus local (Reviews.csv)
# ═══════════════════════════════════════════════════════════════

EXTRA_STOPWORDS = {
    "br", "product", "one", "would", "also", "get", "got", "like",
    "really", "great", "good", "use", "used", "buy", "purchased",
    "make", "made", "much", "well", "even", "time", "food", "taste",
    "flavor", "price", "order", "ordered", "amazon", "review",
}


@st.cache_data(show_spinner="Analizando corpus de reseñas…")
def analyze_corpus(df: pd.DataFrame,
                   text_col: str = "Text",
                   n_top: int = 30) -> dict:
    """
    Análisis NLP completo sobre el DataFrame de reseñas:
    - Limpieza y tokenización
    - Frecuencia de términos (top N)
    - Bigramas más frecuentes
    - Distribución de longitud de reseñas
    - Vocabulario único
    """
    _ensure_nltk()
    stop_en = set(stopwords.words("english")) | EXTRA_STOPWORDS
    stemmer = PorterStemmer()

    all_tokens = []
    bigrams    = []
    lengths    = []

    sample = df[text_col].dropna().head(5000)   # muestra de 5k para velocidad

    for text in sample:
        clean = re.sub(r"[^a-zA-Z\s]", " ", str(text).lower())
        tokens = word_tokenize(clean)
        tokens = [t for t in tokens if t.isalpha() and t not in stop_en and len(t) > 2]
        all_tokens.extend(tokens)
        bigrams.extend([f"{tokens[i]} {tokens[i+1]}"
                        for i in range(len(tokens)-1)])
        lengths.append(len(tokens))

    freq   = Counter(all_tokens).most_common(n_top)
    bigram_freq = Counter(bigrams).most_common(20)

    return {
        "top_words":    pd.DataFrame(freq,        columns=["Palabra", "Frecuencia"]),
        "top_bigrams":  pd.DataFrame(bigram_freq, columns=["Bigrama",  "Frecuencia"]),
        "lengths":      lengths,
        "vocab_size":   len(set(all_tokens)),
        "total_tokens": len(all_tokens),
        "sample_size":  len(sample),
    }


@st.cache_data(show_spinner="Calculando sentimiento por Score…")
def sentiment_by_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega el % de palabras positivas/negativas promedio por score (1–5).
    Usa léxico simple VADER-free: listas cortas de palabras positivas/negativas.
    """
    POSITIVE = {"excellent","amazing","love","best","perfect","delicious",
                "wonderful","fantastic","awesome","happy","great","good",
                "fresh","quality","recommend","tasty","enjoy","pleased"}
    NEGATIVE = {"terrible","awful","worst","bad","horrible","disgusting",
                "disappointed","waste","poor","nasty","bland","stale",
                "returned","refund","gross","cheap","broken","rotten"}

    records = []
    for score, group in df.groupby("Score"):
        texts  = " ".join(group["Text"].dropna().head(500)).lower()
        words  = re.findall(r"[a-z]+", texts)
        total  = max(len(words), 1)
        pos_r  = sum(1 for w in words if w in POSITIVE) / total * 100
        neg_r  = sum(1 for w in words if w in NEGATIVE) / total * 100
        records.append({"Score": score, "% Palabras Positivas": round(pos_r, 3),
                        "% Palabras Negativas": round(neg_r, 3),
                        "Total Reseñas": len(group)})
    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════
# 3. ANÁLISIS COMPARATIVO Web vs. Dataset
# ═══════════════════════════════════════════════════════════════

def compare_web_vs_dataset(scraped_df: pd.DataFrame,
                            reviews_df: pd.DataFrame) -> dict:
    """
    Compara las distribuciones de rating entre datos scrapeados y el dataset.
    """
    if scraped_df.empty or reviews_df.empty:
        return {}

    web_dist = (scraped_df["rating"].value_counts(normalize=True) * 100
                ).sort_index().reset_index()
    web_dist.columns = ["Rating", "% Web Scraping"]

    ds_dist  = (reviews_df["Score"].value_counts(normalize=True) * 100
                ).sort_index().reset_index()
    ds_dist.columns  = ["Rating", "% Dataset Amazon"]

    merged = pd.merge(web_dist, ds_dist, on="Rating", how="outer").fillna(0)
    return {"distribution": merged}


# ═══════════════════════════════════════════════════════════════
# 4. Carga del dataset Reviews.csv
# ═══════════════════════════════════════════════════════════════

REVIEWS_PATH = "data/Reviews.csv"

@st.cache_data(show_spinner="Cargando Reviews.csv…")
def load_reviews(path: str = REVIEWS_PATH,
                 nrows: int = 50_000) -> pd.DataFrame:
    """
    Carga el dataset Amazon Fine Food Reviews.
    Usa solo las primeras `nrows` filas para mantener rendimiento.
    """
    df = pd.read_csv(path, nrows=nrows)
    df.columns = [c.strip() for c in df.columns]
    df["Date"]      = pd.to_datetime(df["Time"], unit="s", errors="coerce")
    df["Sentiment"] = (df["Score"] >= 4).astype(int)   # 1=positivo, 0=negativo
    df["TextLen"]   = df["Text"].fillna("").apply(len)
    df["HelpfulRatio"] = np.where(
        df["HelpfulnessDenominator"] > 0,
        df["HelpfulnessNumerator"] / df["HelpfulnessDenominator"],
        0.0,
    )
    df.dropna(subset=["Text", "Score"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df
