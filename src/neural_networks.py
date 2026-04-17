"""
neural_networks.py — 5 arquitecturas de Redes Neuronales.
  1. MLP simple (baseline)
  2. MLP profundo con Dropout + BatchNormalization
  3. Embedding + LSTM (clasificación de texto)
  4. CNN 1D sobre texto
  5. Autoencoder (detección de anomalías)

BCD-7213 · Universidad LEAD · I Cuatrimestre 2026
"""

import numpy as np
import pandas as pd
import re
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, roc_auc_score,
                              classification_report, mean_squared_error)

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization, Activation,
    Embedding, LSTM, Conv1D, GlobalMaxPooling1D,
    Input, Flatten,
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam

tf.random.set_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# Constantes
# ─────────────────────────────────────────────
MAX_WORDS   = 10_000   # vocabulario para Tokenizer
MAX_LEN     = 100      # longitud máxima de secuencia
EMBED_DIM   = 64       # dimensión del embedding
BATCH_SIZE  = 128
EPOCHS_MAX  = 30


# ─────────────────────────────────────────────
# Preprocesamiento compartido
# ─────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return text.lower().strip()


def prepare_tabular_features(df: pd.DataFrame):
    """Features numéricas para MLP y Autoencoder."""
    feats = df[["Score", "HelpfulRatio", "TextLen"]].copy()
    feats["Score_norm"] = (feats["Score"] - 1) / 4   # 0–1
    feats = feats[["Score_norm", "HelpfulRatio", "TextLen"]].fillna(0)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(feats)
    y = (df["Score"] >= 4).astype(int).values
    return X, y, scaler


def prepare_text_sequences(df: pd.DataFrame, max_words=MAX_WORDS, max_len=MAX_LEN):
    """Tokenización y padding para LSTM y CNN."""
    texts = df["Text"].fillna("").apply(clean_text).tolist()
    tok   = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tok.fit_on_texts(texts)
    seqs  = tok.texts_to_sequences(texts)
    X     = pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")
    y     = (df["Score"] >= 4).astype(int).values
    return X, y, tok


# ═══════════════════════════════════════════════════════
# Red 1: MLP Simple (baseline)
# ═══════════════════════════════════════════════════════

def build_mlp_simple(input_dim: int) -> tf.keras.Model:
    model = Sequential([
        Dense(64,  input_dim=input_dim, activation="relu"),
        Dense(32,  activation="relu"),
        Dense(1,   activation="sigmoid"),
    ], name="MLP_Simple")
    model.compile(optimizer=Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


# ═══════════════════════════════════════════════════════
# Red 2: MLP Profundo con Dropout + BatchNorm
# ═══════════════════════════════════════════════════════

def build_mlp_deep(input_dim: int) -> tf.keras.Model:
    inp = Input(shape=(input_dim,), name="input")
    x   = Dense(256)(inp)
    x   = BatchNormalization()(x)
    x   = Activation("relu")(x)
    x   = Dropout(0.3)(x)
    x   = Dense(128)(x)
    x   = BatchNormalization()(x)
    x   = Activation("relu")(x)
    x   = Dropout(0.3)(x)
    x   = Dense(64)(x)
    x   = Activation("relu")(x)
    x   = Dropout(0.2)(x)
    out = Dense(1, activation="sigmoid", name="output")(x)
    model = Model(inp, out, name="MLP_Deep_BN_Dropout")
    model.compile(optimizer=Adam(5e-4), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


# ═══════════════════════════════════════════════════════
# Red 3: Embedding + LSTM
# ═══════════════════════════════════════════════════════

def build_lstm(vocab_size: int = MAX_WORDS,
               max_len: int   = MAX_LEN,
               embed_dim: int = EMBED_DIM) -> tf.keras.Model:
    model = Sequential([
        Embedding(vocab_size, embed_dim, input_length=max_len,
                  name="embedding"),
        LSTM(64, return_sequences=True, name="lstm_1"),
        Dropout(0.2),
        LSTM(32, name="lstm_2"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1,  activation="sigmoid"),
    ], name="Embedding_LSTM")
    model.compile(optimizer=Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


# ═══════════════════════════════════════════════════════
# Red 4: CNN 1D sobre texto
# ═══════════════════════════════════════════════════════

def build_cnn1d(vocab_size: int = MAX_WORDS,
                max_len: int   = MAX_LEN,
                embed_dim: int = EMBED_DIM) -> tf.keras.Model:
    model = Sequential([
        Embedding(vocab_size, embed_dim, input_length=max_len,
                  name="embedding"),
        Conv1D(128, 5, activation="relu", name="conv1"),
        GlobalMaxPooling1D(name="pool"),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1,  activation="sigmoid"),
    ], name="CNN_1D")
    model.compile(optimizer=Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


# ═══════════════════════════════════════════════════════
# Red 5: Autoencoder (detección de anomalías)
# ═══════════════════════════════════════════════════════

def build_autoencoder(input_dim: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    """
    Retorna (autoencoder_completo, encoder_solo).
    Entrena solo con muestras 'normales' (Score >= 4).
    El error de reconstrucción alto → posible reseña anómala.
    """
    inp = Input(shape=(input_dim,), name="input")
    # Encoder
    enc = Dense(16, activation="relu", name="enc_1")(inp)
    enc = Dense(8,  activation="relu", name="enc_2")(enc)
    # Código latente
    latent = Dense(4, activation="relu", name="latent")(enc)
    # Decoder
    dec = Dense(8,  activation="relu", name="dec_1")(latent)
    dec = Dense(16, activation="relu", name="dec_2")(dec)
    out = Dense(input_dim, activation="sigmoid", name="output")(dec)

    autoencoder = Model(inp, out,    name="Autoencoder")
    encoder     = Model(inp, latent, name="Encoder")
    autoencoder.compile(optimizer=Adam(1e-3), loss="mse")
    return autoencoder, encoder


# ═══════════════════════════════════════════════════════
# Entrenamiento y evaluación unificada
# ═══════════════════════════════════════════════════════

ES = EarlyStopping(monitor="val_loss", patience=4,
                   restore_best_weights=True, verbose=0)


def train_and_evaluate(
    df: pd.DataFrame,
    selected_nets: list,
    epochs: int = 20,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Entrena las redes seleccionadas y retorna:
      metrics_df   — tabla de métricas por red
      histories    — historiales de entrenamiento (loss/accuracy por época)
    """
    sample = df.sample(min(20_000, len(df)), random_state=random_state)

    # ── Preparar features ────────────────────────────────────────────────────
    X_tab, y_tab, _ = prepare_tabular_features(sample)
    X_tr_t, X_te_t, y_tr_t, y_te_t = train_test_split(
        X_tab, y_tab, test_size=test_size, stratify=y_tab,
        random_state=random_state)

    X_seq, y_seq, tok = prepare_text_sequences(sample)
    X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(
        X_seq, y_seq, test_size=test_size, stratify=y_seq,
        random_state=random_state)

    records  = []
    histories = {}

    net_configs = {
        "MLP Simple":             ("tabular", build_mlp_simple,   {"input_dim": X_tab.shape[1]}),
        "MLP Profundo (BN+Drop)": ("tabular", build_mlp_deep,     {"input_dim": X_tab.shape[1]}),
        "Embedding + LSTM":       ("sequence", build_lstm,         {}),
        "CNN 1D":                 ("sequence", build_cnn1d,        {}),
        "Autoencoder":            ("autoenc",  build_autoencoder,  {"input_dim": X_tab.shape[1]}),
    }

    for name in selected_nets:
        if name not in net_configs:
            continue
        mode, builder, kwargs = net_configs[name]
        prog = st.progress(0, text=f"Entrenando {name}…")

        try:
            if mode == "tabular":
                model = builder(**kwargs)
                hist  = model.fit(
                    X_tr_t, y_tr_t,
                    validation_split=0.1,
                    epochs=epochs, batch_size=BATCH_SIZE,
                    callbacks=[ES], verbose=0,
                )
                y_prob = model.predict(X_te_t, verbose=0).flatten()
                y_pred = (y_prob >= 0.5).astype(int)
                acc  = accuracy_score(y_te_t, y_pred)
                auc  = roc_auc_score(y_te_t, y_prob)
                histories[name] = hist.history

            elif mode == "sequence":
                model = builder()
                hist  = model.fit(
                    X_tr_s, y_tr_s,
                    validation_split=0.1,
                    epochs=epochs, batch_size=BATCH_SIZE,
                    callbacks=[ES], verbose=0,
                )
                y_prob = model.predict(X_te_s, verbose=0).flatten()
                y_pred = (y_prob >= 0.5).astype(int)
                acc  = accuracy_score(y_te_s, y_pred)
                auc  = roc_auc_score(y_te_s, y_prob)
                histories[name] = hist.history

            elif mode == "autoenc":
                ae, enc = builder(**kwargs)
                # Entrenar solo con muestras normales (Score>=4)
                normal_mask = y_tr_t == 1
                X_normal    = X_tr_t[normal_mask]
                hist = ae.fit(
                    X_normal, X_normal,
                    validation_split=0.1,
                    epochs=epochs, batch_size=BATCH_SIZE,
                    callbacks=[ES], verbose=0,
                )
                # Anomaly score = MSE de reconstrucción
                X_rec  = ae.predict(X_te_t, verbose=0)
                errors = np.mean((X_te_t - X_rec) ** 2, axis=1)
                thresh = np.percentile(errors, 75)
                y_pred = (errors >= thresh).astype(int)
                # Invertir: anomalía (1) = negativo (0 en y_te_t)
                y_pred_inv = 1 - y_pred
                acc  = accuracy_score(y_te_t, y_pred_inv)
                auc  = roc_auc_score(y_te_t, 1 - errors / errors.max())
                histories[name] = hist.history

            records.append({
                "Red Neuronal": name,
                "Accuracy":     round(acc, 4),
                "AUC":          round(auc, 4),
                "Épocas reales": len(histories[name]["loss"]),
            })

        except Exception as e:
            records.append({"Red Neuronal": name, "Accuracy": None,
                            "AUC": None, "Épocas reales": 0,
                            "Error": str(e)})
        finally:
            prog.empty()

    metrics_df = pd.DataFrame(records).sort_values("AUC", ascending=False,
                                                     na_position="last")
    return metrics_df, histories
