"""
app2.py — Aplicación Streamlit · Caso de Estudio #2
Integra: Web Mining + 5 Redes Neuronales + Reglas de Asociación
sobre el dataset Amazon Fine Food Reviews.

BCD-7213 · Minería de Datos Avanzada · Universidad LEAD
I Cuatrimestre 2026 · Dr. Juan Murillo-Morera
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from src.webmining        import (load_reviews, scrape_multiple_genres,
                                   analyze_corpus, sentiment_by_score,
                                   compare_web_vs_dataset, GENRE_MAP)
from src.neural_networks  import train_and_evaluate
from src.association_rules import (binarize_reviews, binarize_transactions,
                                    mine_rules, interpret_rules,
                                    frequent_items_summary)

# ══════════════════════════════════════════════════════════════════════════════
# Config de página
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="BCD-7213 · Caso #2 · Amazon Reviews",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-title {
    background: linear-gradient(135deg,#1a3a5c 0%,#2c6fad 100%);
    color:white; padding:1.4rem 2rem; border-radius:12px;
    margin-bottom:1.2rem; box-shadow:0 4px 15px rgba(26,58,92,.3);
}
.main-title h1{margin:0;font-size:1.55rem;font-weight:700}
.main-title p {margin:.2rem 0 0;font-size:.84rem;opacity:.85}
.badge {
    display:inline-block; background:#e8601c; color:white;
    padding:.2rem .7rem; border-radius:20px;
    font-size:.78rem; font-weight:600; margin-bottom:.6rem;
}
div[data-testid="metric-container"]{
    background:#f0f4f8; border-radius:10px;
    padding:.8rem 1rem; border-left:4px solid #1a3a5c;
}
[data-testid="stSidebar"]{background:#1a3a5c}
[data-testid="stSidebar"] *{color:#ecf0f1 !important}
hr{border-color:#d5dde8;margin:1.2rem 0}
.info-box{
    background:#eaf4fb; border-left:4px solid #2c6fad;
    padding:.8rem 1.1rem; border-radius:6px;
    margin:.8rem 0; font-size:.9rem;
}
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-title">
    <h1>🛒 BCD-7213 · Caso #2 · Web Mining + Redes Neuronales + Reglas de Asociación</h1>
    <p>Universidad LEAD · I Cuatrimestre 2026 · Dr. Juan Murillo-Morera &nbsp;|&nbsp;
       Dataset: <b>Amazon Fine Food Reviews</b> (568K reseñas)</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧭 Módulo")
    module = st.radio("", [
        "📊 Exploración del Dataset",
        "🌐 Web Mining",
        "🧠 Redes Neuronales",
        "🔗 Reglas de Asociación",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("### ⚙️ Config Global")
    nrows       = st.select_slider("Filas a cargar", [10_000,25_000,50_000,100_000], 50_000)
    random_seed = st.number_input("Semilla", 0, 9999, 42)
    st.markdown("---")
    st.markdown("<small style='color:#95a5a6'>BCD-7213 · LEAD 2026</small>",
                unsafe_allow_html=True)

# ── Carga del dataset ────────────────────────────────────────────────────────
DATA_PATH = "data/Reviews.csv"

if not os.path.exists(DATA_PATH):
    st.error(f"⚠️ No se encontró el archivo **{DATA_PATH}**. "
             "Coloca el archivo `Reviews.csv` en la carpeta `data/` del proyecto.")
    st.stop()

df = load_reviews(DATA_PATH, nrows=nrows)


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 0 — Exploración
# ══════════════════════════════════════════════════════════════════════════════
if module == "📊 Exploración del Dataset":
    st.markdown('<span class="badge">📊 Exploración del Dataset</span>',
                unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Reseñas cargadas", f"{len(df):,}")
    c2.metric("Usuarios únicos",  f"{df['UserId'].nunique():,}")
    c3.metric("Productos únicos", f"{df['ProductId'].nunique():,}")
    c4.metric("% Positivas (≥4★)", f"{df['Sentiment'].mean()*100:.1f}%")

    st.markdown("---")
    tab1,tab2,tab3 = st.tabs(["🗃️ Muestra","📊 Distribuciones","📅 Temporal"])

    with tab1:
        st.dataframe(df[["Id","ProductId","UserId","Score",
                          "Summary","TextLen","HelpfulRatio"]].head(200),
                     use_container_width=True, height=380)

    with tab2:
        c1,c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x="Score", nbins=5,
                               title="Distribución de Scores (1–5)",
                               color_discrete_sequence=["#1a3a5c"],
                               template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(df, x="TextLen", nbins=60,
                               title="Longitud de Reseñas (caracteres)",
                               color_discrete_sequence=["#e8601c"],
                               template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        c3,c4 = st.columns(2)
        with c3:
            sent = df["Sentiment"].value_counts()
            fig  = px.pie(values=sent.values,
                          names=["Positiva (≥4★)","Negativa/Neutral"],
                          title="Balance de Sentimiento",
                          color_discrete_sequence=["#2ecc71","#e8601c"])
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            fig = px.box(df, x="Score", y="TextLen",
                         title="Longitud de reseña por Score",
                         color="Score", template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        ts = (df.set_index("Date")["Score"]
                .resample("ME").mean().dropna().reset_index())
        ts.columns = ["Fecha","Score Promedio"]
        fig = px.line(ts, x="Fecha", y="Score Promedio",
                      title="Evolución del Score Promedio Mensual",
                      template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 1 — Web Mining
# ══════════════════════════════════════════════════════════════════════════════
elif module == "🌐 Web Mining":
    st.markdown('<span class="badge">🌐 Web Mining</span>', unsafe_allow_html=True)

    st.markdown('<div class="info-box">💡 <b>Web Mining</b> integra dos fuentes: '
                '(1) scraping en vivo de <b>Books to Scrape</b> (sitio de práctica público) '
                'para extraer títulos, precios y ratings; y '
                '(2) análisis NLP del corpus de reseñas del dataset Amazon local.</div>',
                unsafe_allow_html=True)

    tab_scrape, tab_nlp, tab_compare = st.tabs([
        "🕷️ Web Scraping", "📝 Análisis NLP del Corpus", "🔍 Web vs. Dataset"
    ])

    # ── Tab 1: Scraping ──────────────────────────────────────────────────────
    with tab_scrape:
        st.markdown("#### Scraping de Books to Scrape")
        st.markdown("Extrae libros en tiempo real desde [books.toscrape.com](https://books.toscrape.com) "
                    "— sitio público diseñado para práctica de scraping.")

        with st.sidebar:
            st.markdown("### 🕷️ Config Scraping")
            sel_genres = st.multiselect(
                "Géneros a scrapear",
                list(GENRE_MAP.keys()),
                default=["Mystery","Romance"],
            )
            max_pages = st.slider("Páginas por género", 1, 5, 2)

        if st.button("🚀 Ejecutar Scraping", type="primary"):
            with st.spinner("Scrapeando datos web…"):
                scraped_df = scrape_multiple_genres(sel_genres, max_pages)
            st.session_state["scraped_df"] = scraped_df

        if "scraped_df" in st.session_state:
            sc = st.session_state["scraped_df"]
            if sc.empty:
                st.warning("No se obtuvieron resultados. Verifica tu conexión a internet.")
            else:
                c1,c2,c3 = st.columns(3)
                c1.metric("Libros scrapeados", f"{len(sc):,}")
                c2.metric("Géneros",            f"{sc['genre'].nunique()}")
                c3.metric("Precio promedio",    f"£{sc['price'].mean():.2f}")

                st.dataframe(sc, use_container_width=True, height=320)

                c1,c2 = st.columns(2)
                with c1:
                    fig = px.histogram(sc, x="rating", color="genre",
                                       barmode="group",
                                       title="Distribución de Ratings por Género",
                                       template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    avg = sc.groupby("genre")["price"].mean().reset_index()
                    fig = px.bar(avg, x="genre", y="price", color="genre",
                                 title="Precio Promedio por Género",
                                 template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("👈 Selecciona géneros y presiona **Ejecutar Scraping**.")

    # ── Tab 2: NLP ───────────────────────────────────────────────────────────
    with tab_nlp:
        st.markdown("#### Análisis NLP del Corpus de Reseñas Amazon")

        if st.button("🔍 Analizar Corpus", type="primary"):
            nlp_results = analyze_corpus(df)
            st.session_state["nlp_results"] = nlp_results

        if "nlp_results" in st.session_state:
            res = st.session_state["nlp_results"]

            c1,c2,c3 = st.columns(3)
            c1.metric("Reseñas analizadas",  f"{res['sample_size']:,}")
            c2.metric("Vocabulario único",   f"{res['vocab_size']:,}")
            c3.metric("Total tokens",        f"{res['total_tokens']:,}")

            # Nube de palabras
            st.markdown("##### ☁️ Nube de Palabras")
            word_freq = dict(zip(res["top_words"]["Palabra"],
                                 res["top_words"]["Frecuencia"]))
            wc = WordCloud(width=900, height=380, background_color="white",
                           colormap="Blues", max_words=80).generate_from_frequencies(word_freq)
            fig_wc, ax = plt.subplots(figsize=(11, 4))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig_wc)
            plt.close()

            c1,c2 = st.columns(2)
            with c1:
                st.markdown("##### 📊 Top 20 Palabras")
                fig = px.bar(res["top_words"].head(20),
                             x="Frecuencia", y="Palabra", orientation="h",
                             color="Frecuencia", color_continuous_scale="Blues",
                             title="Términos más frecuentes",
                             template="plotly_white")
                fig.update_layout(yaxis=dict(autorange="reversed"), height=480)
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                st.markdown("##### 🔤 Top 15 Bigramas")
                fig = px.bar(res["top_bigrams"].head(15),
                             x="Frecuencia", y="Bigrama", orientation="h",
                             color="Frecuencia", color_continuous_scale="Oranges",
                             title="Bigramas más frecuentes",
                             template="plotly_white")
                fig.update_layout(yaxis=dict(autorange="reversed"), height=480)
                st.plotly_chart(fig, use_container_width=True)

            # Longitud de reseñas
            fig = px.histogram(x=res["lengths"], nbins=50,
                               title="Distribución de Longitud de Reseñas (tokens)",
                               color_discrete_sequence=["#1a3a5c"],
                               labels={"x":"Tokens"},
                               template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

            # Sentimiento por score
            st.markdown("##### 💬 Sentimiento léxico por Score")
            sent_df = sentiment_by_score(df)
            fig = px.bar(sent_df, x="Score",
                         y=["% Palabras Positivas","% Palabras Negativas"],
                         barmode="group",
                         title="% Palabras Positivas vs Negativas por Score",
                         template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("👆 Presiona **Analizar Corpus** para ejecutar el análisis NLP.")

    # ── Tab 3: Comparativa ───────────────────────────────────────────────────
    with tab_compare:
        st.markdown("#### Comparación: Datos Web vs. Dataset Amazon")

        if ("scraped_df" in st.session_state and
                not st.session_state["scraped_df"].empty):
            result = compare_web_vs_dataset(
                st.session_state["scraped_df"], df)
            if result:
                dist = result["distribution"]
                fig = px.bar(dist, x="Rating",
                             y=["% Web Scraping","% Dataset Amazon"],
                             barmode="group",
                             title="Distribución de Ratings: Web Scraping vs. Dataset",
                             template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(dist, use_container_width=True)
        else:
            st.info("Primero ejecuta el scraping en la pestaña **🕷️ Web Scraping**.")


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 2 — Redes Neuronales
# ══════════════════════════════════════════════════════════════════════════════
elif module == "🧠 Redes Neuronales":
    st.markdown('<span class="badge">🧠 Redes Neuronales</span>', unsafe_allow_html=True)
    st.markdown("**Tarea:** Clasificación de sentimiento de reseñas — Positivo (Score ≥ 4) vs. Negativo/Neutral.")

    ALL_NETS = [
        "MLP Simple",
        "MLP Profundo (BN+Drop)",
        "Embedding + LSTM",
        "CNN 1D",
        "Autoencoder",
    ]

    with st.sidebar:
        st.markdown("### 🧠 Config Redes")
        sel_nets = st.multiselect("Redes a entrenar", ALL_NETS, default=ALL_NETS[:3])
        epochs   = st.slider("Épocas máximas", 5, 50, 15)
        test_sz  = st.slider("Tamaño test (%)", 10, 30, 20) / 100

    # Descripciones de cada red
    with st.expander("📖 Descripción de las 5 arquitecturas"):
        st.markdown("""
| # | Red | Características | Tarea |
|---|-----|----------------|-------|
| 1 | **MLP Simple** | 3 capas densas (64→32→1) | Baseline de clasificación |
| 2 | **MLP Profundo (BN+Drop)** | 4 capas + BatchNorm + Dropout 30% | Clasificación con regularización |
| 3 | **Embedding + LSTM** | Embedding 64d + 2 capas LSTM | Clasificación secuencial de texto |
| 4 | **CNN 1D** | Embedding + Conv1D(128,k=5) + GlobalMaxPool | Patrones locales en texto |
| 5 | **Autoencoder** | Encoder 16→8→4 / Decoder 4→8→16 | Detección de reseñas anómalas |
        """)

    st.markdown("---")

    if not sel_nets:
        st.warning("Selecciona al menos una red.")
        st.stop()

    if st.button("🚀 Entrenar Redes Neuronales", type="primary"):
        with st.spinner("Entrenando redes… (puede tomar 2-5 minutos)"):
            metrics_df, histories = train_and_evaluate(
                df, sel_nets, epochs=epochs,
                test_size=test_sz, random_state=int(random_seed),
            )
        st.session_state["nn_metrics"]  = metrics_df
        st.session_state["nn_histories"] = histories

    if "nn_metrics" in st.session_state:
        metrics_df = st.session_state["nn_metrics"]
        histories  = st.session_state["nn_histories"]

        st.markdown("#### 🏆 Tabla de Benchmarking — Redes Neuronales")
        st.dataframe(
            metrics_df.set_index("Red Neuronal").style
                .background_gradient(cmap="YlGn",
                    subset=[c for c in metrics_df.columns
                            if c not in ("Red Neuronal","Épocas reales","Error")])
                .format("{:.4f}", subset=["Accuracy","AUC"],
                        na_rep="—"),
            use_container_width=True,
        )

        best = metrics_df.dropna(subset=["AUC"]).iloc[0]["Red Neuronal"]
        st.success(f"✅ Mejor red por AUC: **{best}**  "
                   f"(AUC = {metrics_df.dropna(subset=['AUC']).iloc[0]['AUC']:.4f})")

        tab_loss, tab_acc, tab_comp = st.tabs([
            "📉 Curvas de Pérdida", "📈 Curvas de Accuracy", "📊 Comparación"
        ])

        palette = px.colors.qualitative.Set2

        with tab_loss:
            fig = go.Figure()
            for i,(name, hist) in enumerate(histories.items()):
                if "loss" in hist:
                    fig.add_trace(go.Scatter(
                        y=hist["loss"], name=f"{name} (train)",
                        line=dict(color=palette[i%len(palette)], width=2)))
                if "val_loss" in hist:
                    fig.add_trace(go.Scatter(
                        y=hist["val_loss"], name=f"{name} (val)",
                        line=dict(color=palette[i%len(palette)], dash="dot", width=1.5)))
            fig.update_layout(title="Curvas de Pérdida (Loss) por Época",
                              xaxis_title="Época", yaxis_title="Loss",
                              height=450, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with tab_acc:
            fig = go.Figure()
            for i,(name, hist) in enumerate(histories.items()):
                if "accuracy" in hist:
                    fig.add_trace(go.Scatter(
                        y=hist["accuracy"], name=f"{name} (train)",
                        line=dict(color=palette[i%len(palette)], width=2)))
                if "val_accuracy" in hist:
                    fig.add_trace(go.Scatter(
                        y=hist["val_accuracy"], name=f"{name} (val)",
                        line=dict(color=palette[i%len(palette)], dash="dot", width=1.5)))
            fig.update_layout(title="Curvas de Accuracy por Época",
                              xaxis_title="Época", yaxis_title="Accuracy",
                              height=450, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with tab_comp:
            clean = metrics_df.dropna(subset=["AUC"])
            fig = px.bar(clean, x="Red Neuronal", y="AUC",
                         color="AUC", color_continuous_scale="Blues",
                         title="Comparación AUC entre Redes",
                         template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

            fig2 = px.bar(clean, x="Red Neuronal", y="Accuracy",
                          color="Accuracy", color_continuous_scale="Greens",
                          title="Comparación Accuracy entre Redes",
                          template="plotly_white")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("👈 Selecciona las redes y presiona **Entrenar Redes Neuronales**.")


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO 3 — Reglas de Asociación
# ══════════════════════════════════════════════════════════════════════════════
elif module == "🔗 Reglas de Asociación":
    st.markdown('<span class="badge">🔗 Reglas de Asociación</span>', unsafe_allow_html=True)
    st.markdown("Descubre patrones frecuentes entre **Score, Helpfulness, longitud "
                "de reseña y comportamiento de usuario** usando el algoritmo Apriori.")

    st.markdown('<div class="info-box">💡 <b>Interpretación:</b> Una regla A → B con '
                'Lift > 1 indica que A y B aparecen juntos con más frecuencia de '
                'lo esperado por azar. Confianza = P(B|A). Soporte = P(A∪B).</div>',
                unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### 🔗 Config Apriori")
        min_sup  = st.slider("Soporte mínimo",    0.01, 0.50, 0.10, 0.01)
        min_conf = st.slider("Confianza mínima",  0.30, 0.99, 0.60, 0.01)
        min_lift = st.slider("Lift mínimo",       1.0,  5.0,  1.0,  0.1)
        max_len  = st.slider("Longitud máx. regla", 2,   4,    3)
        mode_sel = st.radio("Modo de transacciones",
                            ["Por reseña individual", "Por producto"])
        sample_n = st.slider("Muestra (filas)", 2000, 20000, 10000, 1000)

    if st.button("🚀 Ejecutar Apriori", type="primary"):
        with st.spinner("Minando reglas de asociación…"):
            if mode_sel == "Por reseña individual":
                df_bin = binarize_reviews(df, sample_n=sample_n)
            else:
                df_bin = binarize_transactions(df, sample_n=sample_n)

            rules_df = mine_rules(df_bin, min_sup, min_conf, min_lift, max_len)
            freq_df  = frequent_items_summary(df_bin, min_sup)

        st.session_state["rules_df"] = rules_df
        st.session_state["freq_df"]  = freq_df

    if "rules_df" in st.session_state:
        rules_df = st.session_state["rules_df"]
        freq_df  = st.session_state["freq_df"]

        tab_rules, tab_freq, tab_viz = st.tabs([
            "📋 Reglas encontradas", "📊 Ítems frecuentes", "📈 Visualizaciones"
        ])

        with tab_rules:
            if rules_df.empty:
                st.warning("No se encontraron reglas con esos parámetros. "
                           "Reduce el soporte o la confianza mínima.")
            else:
                st.metric("Reglas encontradas", f"{len(rules_df):,}")
                st.dataframe(
                    rules_df.style.background_gradient(
                        cmap="YlOrRd", subset=["Lift","Confianza","Soporte"])
                    .format("{:.4f}", subset=["Soporte","Confianza","Lift",
                                              "Leverage","Conviction"]),
                    use_container_width=True, height=420,
                )
                st.markdown("#### 💬 Interpretación de las top 5 reglas")
                for line in interpret_rules(rules_df, top_n=5):
                    st.markdown(line)

        with tab_freq:
            if not freq_df.empty:
                st.markdown("#### Ítems más frecuentes en el corpus")
                fig = px.bar(freq_df.head(15), x="Soporte", y="Ítem",
                             orientation="h",
                             color="Soporte", color_continuous_scale="Blues",
                             title="Soporte de Ítems Individuales",
                             template="plotly_white")
                fig.update_layout(yaxis=dict(autorange="reversed"), height=440)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(freq_df, use_container_width=True)

        with tab_viz:
            if not rules_df.empty:
                # Scatter Soporte vs Confianza con tamaño = Lift
                fig = px.scatter(
                    rules_df, x="Soporte", y="Confianza",
                    size="Lift", color="Lift",
                    hover_data=["Antecedentes","Consecuentes","Lift"],
                    color_continuous_scale="Viridis",
                    title="Soporte vs. Confianza (tamaño = Lift)",
                    template="plotly_white", height=480,
                )
                st.plotly_chart(fig, use_container_width=True)

                # Heatmap top reglas
                top20 = rules_df.head(20).copy()
                fig2 = px.bar(top20, x="Lift", y="Antecedentes",
                              orientation="h", color="Confianza",
                              color_continuous_scale="RdYlGn",
                              hover_data=["Consecuentes","Soporte"],
                              title="Top 20 Reglas por Lift",
                              template="plotly_white", height=520)
                fig2.update_layout(yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("👈 Configura los parámetros y presiona **Ejecutar Apriori**.")

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#95a5a6;font-size:.8rem'>"
    "BCD-7213 · Minería de Datos Avanzada · Universidad LEAD · "
    "I Cuatrimestre 2026 · Dr. Juan Murillo-Morera</p>",
    unsafe_allow_html=True,
)
