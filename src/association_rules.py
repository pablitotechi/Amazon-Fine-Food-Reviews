"""
association_rules.py — Reglas de Asociación con Apriori.
Descubre patrones entre Score, Helpfulness, categorías de texto
y comportamiento de compra en el dataset de reseñas Amazon.

BCD-7213 · Universidad LEAD · I Cuatrimestre 2026
"""

import pandas as pd
import numpy as np
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


# ═══════════════════════════════════════════════════════
# 1. Binarización del dataset para Apriori
# ═══════════════════════════════════════════════════════

def binarize_reviews(df: pd.DataFrame, sample_n: int = 15_000) -> pd.DataFrame:
    """
    Convierte el DataFrame de reseñas en una matriz binaria (one-hot)
    agrupada por (UserId, ProductId) — cada fila = una 'transacción' de usuario.

    Items generados:
      Score_High  / Score_Low
      Helpful_Yes / Helpful_No
      Verified    (HelpfulnessNumerator > 0)
      LongReview  (TextLen > mediana)
      Repeat_User (usuario con > 1 reseña)
    """
    sample = df.sample(min(sample_n, len(df)), random_state=42).copy()

    med_len   = sample["TextLen"].median()
    user_freq = sample["UserId"].value_counts()

    sample["Score_High"]   = sample["Score"] >= 4
    sample["Score_Low"]    = sample["Score"] <= 2
    sample["Score_Mid"]    = sample["Score"] == 3
    sample["Helpful_Yes"]  = sample["HelpfulnessNumerator"] > 0
    sample["Helpful_No"]   = sample["HelpfulnessNumerator"] == 0
    sample["Long_Review"]  = sample["TextLen"] > med_len
    sample["Short_Review"] = sample["TextLen"] <= med_len
    sample["Verified"]     = sample["HelpfulnessDenominator"] > 0
    sample["Repeat_User"]  = sample["UserId"].map(user_freq) > 1

    bool_cols = [
        "Score_High", "Score_Low", "Score_Mid",
        "Helpful_Yes", "Helpful_No",
        "Long_Review", "Short_Review",
        "Verified", "Repeat_User",
    ]
    matrix = sample[bool_cols].astype(bool)
    return matrix


def binarize_transactions(df: pd.DataFrame,
                           sample_n: int = 10_000) -> pd.DataFrame:
    """
    Alternativa: agrupa por ProductId y crea transacciones de
    'qué combinaciones de items aparecen juntos en el mismo producto'.
    Útil para reglas del tipo: {Score_High, Long_Review} → {Verified}.
    """
    sample = df.sample(min(sample_n, len(df)), random_state=42).copy()

    med_len = sample["TextLen"].median()
    sample["item_score"]  = sample["Score"].apply(
        lambda s: "Score_High" if s >= 4 else ("Score_Low" if s <= 2 else "Score_Mid"))
    sample["item_help"]   = sample["HelpfulnessNumerator"].apply(
        lambda h: "Helpful_Yes" if h > 0 else "Helpful_No")
    sample["item_len"]    = sample["TextLen"].apply(
        lambda l: "Long_Review" if l > med_len else "Short_Review")
    sample["item_verif"]  = sample["HelpfulnessDenominator"].apply(
        lambda d: "Verified" if d > 0 else "Unverified")

    # Construir transacciones por ProductId (top productos)
    top_products = sample["ProductId"].value_counts().head(500).index
    sample = sample[sample["ProductId"].isin(top_products)]

    transactions = []
    for _, group in sample.groupby("ProductId"):
        items = set(group["item_score"].tolist() +
                    group["item_help"].tolist()  +
                    group["item_len"].tolist()   +
                    group["item_verif"].tolist())
        transactions.append(list(items))

    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    return pd.DataFrame(te_array, columns=te.columns_)


# ═══════════════════════════════════════════════════════
# 2. Minería de reglas con Apriori
# ═══════════════════════════════════════════════════════

def mine_rules(
    df_bin: pd.DataFrame,
    min_support: float    = 0.10,
    min_confidence: float = 0.60,
    min_lift: float       = 1.0,
    max_len: int          = 3,
) -> pd.DataFrame:
    """
    Aplica Apriori y extrae reglas de asociación.

    Returns:
        DataFrame con antecedents, consequents, support,
        confidence, lift, leverage, conviction ordenado por lift desc.
    """
    try:
        freq_items = apriori(
            df_bin,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
        if freq_items.empty:
            return pd.DataFrame()

        rules = association_rules(
            freq_items,
            metric="confidence",
            min_threshold=min_confidence,
        )
        rules = rules[rules["lift"] >= min_lift].copy()
        rules.sort_values("lift", ascending=False, inplace=True)
        rules.reset_index(drop=True, inplace=True)

        # Convertir frozensets a strings legibles
        rules["Antecedentes"]  = rules["antecedents"].apply(
            lambda x: " & ".join(sorted(x)))
        rules["Consecuentes"]  = rules["consequents"].apply(
            lambda x: " & ".join(sorted(x)))
        rules["Soporte"]       = rules["support"].round(4)
        rules["Confianza"]     = rules["confidence"].round(4)
        rules["Lift"]          = rules["lift"].round(4)
        rules["Leverage"]      = rules["leverage"].round(4)
        rules["Conviction"]    = rules["conviction"].round(4)

        return rules[[
            "Antecedentes", "Consecuentes",
            "Soporte", "Confianza", "Lift", "Leverage", "Conviction"
        ]]

    except Exception as e:
        st.error(f"Error en Apriori: {e}")
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════
# 3. Interpretación automática de reglas
# ═══════════════════════════════════════════════════════

def interpret_rules(rules_df: pd.DataFrame, top_n: int = 5) -> list[str]:
    """
    Genera frases explicativas en español para las top N reglas.
    """
    if rules_df.empty:
        return ["No se encontraron reglas con los parámetros dados."]

    interpretations = []
    for _, row in rules_df.head(top_n).iterrows():
        frase = (
            f"📌 Cuando una reseña tiene **{row['Antecedentes']}**, "
            f"en el **{row['Confianza']*100:.1f}%** de los casos también presenta "
            f"**{row['Consecuentes']}** "
            f"(soporte={row['Soporte']:.3f}, lift={row['Lift']:.2f})."
        )
        interpretations.append(frase)
    return interpretations


# ═══════════════════════════════════════════════════════
# 4. Estadísticas de ítems frecuentes
# ═══════════════════════════════════════════════════════

def frequent_items_summary(df_bin: pd.DataFrame,
                            min_support: float = 0.10) -> pd.DataFrame:
    """Retorna los ítems frecuentes con su soporte, ordenados desc."""
    try:
        freq = apriori(df_bin, min_support=min_support,
                       use_colnames=True, max_len=1)
        freq["itemset_str"] = freq["itemsets"].apply(
            lambda x: " & ".join(sorted(x)))
        return (freq[["itemset_str", "support"]]
                .rename(columns={"itemset_str": "Ítem", "support": "Soporte"})
                .sort_values("Soporte", ascending=False)
                .reset_index(drop=True))
    except Exception:
        return pd.DataFrame()
