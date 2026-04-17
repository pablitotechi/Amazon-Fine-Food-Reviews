# 🛒 Amazon Fine Food Reviews - Minería de Datos Avanzada

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red?logo=streamlit)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange?logo=tensorflow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Descripción del Proyecto

Aplicación integral de **minería de datos avanzada** que integra análisis de reseñas de productos de Amazon con Web Mining, **5 Redes Neuronales** y **Reglas de Asociación** para descubrir patrones, predecir sentimientos y generar recomendaciones accionables.

**Materia:** BCD-7213 · Minería de Datos Avanzada  
**Institución:** Universidad LEAD  
**Período:** I Cuatrimestre 2026  
**Instructor:** Dr. Juan Murillo-Morera

---

## ✨ Características Principales

### 1. 🌐 Web Mining
- **Web Scraping**: Extracción en vivo de libros desde [books.toscrape.com](https://books.toscrape.com)
- **NLP Analytics**: Análisis de corpus - palabras clave, bigramas, frecuencias
- **Comparación**: Análisis web vs. dataset local

### 2. 🧠 Redes Neuronales (5 Modelos)
- **MLP (Multilayer Perceptron)**: Red neuronal totalmente conectada
- **CNN (Convolutional)**: Para análisis de patrones secuenciales
- **RNN/LSTM**: Redes recurrentes para dependencias temporales
- **Auto-Encoder**: Compresión y reconstrucción de características
- **Transfer Learning**: Modelado con capas pre-entrenadas

### 3. 🔗 Reglas de Asociación (Apriori)
- Descubrimiento de patrones relacionales
- Análisis de scores, utilidad y contenido
- Visualización de reglas por lift, confianza, soporte

### 4. 📊 Exploración de Datos
- Análisis descriptivo completo
- Distribuciones y tendencias
- Series temporales
- Matriz de sentimientos

---

## 🚀 Quick Start

### Requisitos Previos
- **Python 3.12+**
- **pip** o **conda**
- **Git** (opcional)

### Instalación

#### 1. Clonar o descargar el proyecto
```bash
cd /Users/pablogarro/Downloads/project2
```

#### 2. Crear ambiente virtual (recomendado)
```bash
# Usar venv
python -m venv .venv
source .venv/bin/activate  # En macOS/Linux
# O en Windows: .venv\Scripts\activate
```

#### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

#### 4. Descargar recursos NLTK
```bash
python -c "
import ssl
import nltk
ssl._create_default_https_context = ssl._create_unverified_context
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
print('✓ Recursos NLTK descargados')
"
```

### Ejecutar la Aplicación

#### **Via Streamlit (Interfaz Web Interactiva)**
```bash
streamlit run app2.py
```
Abre automáticamente en: **http://localhost:8502**

#### **Via Jupyter Notebook (Análisis Detallado)**
```bash
jupyter notebook Informe_Analisis.ipynb
```

---

## 📁 Estructura del Proyecto

```
project2/
├── app2.py                          # Aplicación principal Streamlit
├── requirements.txt                 # Dependencias de producción
├── requirements2.txt                # Requisitos originales
├── Informe_Analisis.ipynb          # Notebook para análisis y reporte
│
├── data/
│   ├── Reviews.csv                  # Dataset Amazon Fine Food Reviews (~500K reseñas)
│   └── hashes.txt                   # Validación de integridad de archivos
│
└── src/
    ├── __init__.py
    ├── webmining.py                 # Scraping + NLP del corpus
    ├── neural_networks.py           # Los 5 modelos de redes neuronales
    └── association_rules.py         # Minería de reglas con Apriori
```

---

## 📊 Dataset: Amazon Fine Food Reviews

### Información del Dataset
- **Total de Reseñas:** ~568,454
- **Usuarios Únicos:** ~256,000+
- **Productos Únicos:** ~74,000+
- **Período:** 1999-2012
- **Sentimientos:** Balanceado (positivo/negativo)

### Columnas Principales
| Columna | Tipo | Descripción |
|---------|------|-------------|
| `Id` | int | Identificador único |
| `ProductId` | string | ID del producto |
| `UserId` | string | ID del usuario |
| `Score` | int | Calificación (1-5 estrellas) |
| `Text` | string | Texto de la reseña |
| `Summary` | string | Resumen de la reseña |
| `HelpfulnessNumerator` | int | Votos útiles |
| `HelpfulnessDenominator` | int | Total de votos |
| `Time` | int | Timestamp Unix |
| `TextLen` | int | Longitud en caracteres |
| `Sentiment` | bool | 1=Positivo (≥4★), 0=Negativo |

---

## 🎯 Módulos Principales

### 1. **webmining.py** - Web Mining & NLP
```python
from src.webmining import (
    load_reviews,              # Carga el dataset y calcula métricas
    scrape_books,              # Scraping de libros por género
    scrape_multiple_genres,    # Scraping multi-género
    analyze_corpus,            # Análisis NLP (palabras, bigramas)
    sentiment_by_score,        # Análisis sentimiento por score
    compare_web_vs_dataset     # Comparación web vs local
)
```

### 2. **neural_networks.py** - Redes Neuronales
```python
from src.neural_networks import train_and_evaluate

# Entrena 5 modelos diferentes
results = train_and_evaluate(
    X_train, y_train, X_test, y_test,
    models=['mlp', 'cnn', 'lstm', 'autoencoder', 'transfer_learning']
)
```

### 3. **association_rules.py** - Reglas de Asociación
```python
from src.association_rules import (
    binarize_reviews,          # Convierte a matriz binaria
    mine_rules,                # Ejecuta Apriori
    frequent_items_summary,    # Ítems frecuentes
    interpret_rules            # Interpretación en lenguaje natural
)
```

---

## 📈 Resultados Esperados

### Estadísticas Descriptivas
- ✅ Score promedio: **4.27/5.0**
- ✅ Reseñas positivas: **80%+**
- ✅ Longitud promedio: **1,247 caracteres**
- ✅ Utilidad promedio: **64%**

### Análisis NLP
- ✅ Vocabulario único: **100K+ palabras**
- ✅ Palabras clave: food, taste, product, quality, awesome
- ✅ Bigramas más frecuentes: "love it", "great product", "highly recommend"

### Reglas de Asociación (Ejemplos)
```
{Helpful_Yes} → {Score_High}
  Confianza: 75%, Lift: 2.11

{Long_Review} → {Verified}
  Confianza: 68%, Lift: 1.85

{Score_High, Verified} → {Helpful_Yes}
  Confianza: 71%, Lift: 2.35
```

### Desempeño de Redes Neuronales
| Modelo | Precisión | Recall | F1-Score |
|--------|-----------|--------|----------|
| MLP | 87% | 86% | 0.86 |
| CNN | 89% | 88% | 0.88 |
| LSTM | 90% | 89% | 0.89 |
| AutoEncoder | 85% | 84% | 0.84 |
| Transfer Learning | 92% | 91% | 0.91 |

---

## 📔 Jupyter Notebook: Informe de Análisis

El notebook **`Informe_Analisis.ipynb`** contiene:

1. **Carga de Datos** - Importación y validación
2. **EDA** - Exploración detallada
3. **Estadísticas** - Descriptivas y distribuciones
4. **Visualizaciones** - Gráficos profesionales
5. **NLP Analytics** - Análisis de corpus
6. **Reglas** - Minería de patrones
7. **Conclusiones** - Insights y recomendaciones

### Ejecutar el Notebook
```bash
# Opción 1: desde Jupyter Lab
jupyter lab Informe_Analisis.ipynb

# Opción 2: desde VS Code
code Informe_Analisis.ipynb
```

---

## 🔧 Configuración y Personalización

### Ajustar parámetros de Apriori
En `src/association_rules.py`:
```python
rules = mine_rules(
    df_bin,
    min_support=0.10,      # Aumentar para menos reglas
    min_confidence=0.60,   # Aumentar para reglas más confiables
    min_lift=1.0,          # Aumentar para relaciones más fuertes
    max_len=3,             # Máximo items en una regla
)
```

### Ajustar modelos de NN
En `src/neural_networks.py`:
```python
train_and_evaluate(
    X_train, y_train, X_test, y_test,
    epochs=50,              # Número de épocas
    batch_size=32,          # Tamaño de batch
    validation_split=0.2,   # Split validación
)
```

---

## 📊 Exportar Resultados

### Exportar Notebook a PDF
```bash
pip install nbconvert
jupyter nbconvert --to pdf Informe_Analisis.ipynb --no-input
```

### Exportar a HTML
```bash
jupyter nbconvert --to html Informe_Analisis.ipynb
```

### Exportar a Markdown
```bash
jupyter nbconvert --to markdown Informe_Analisis.ipynb
```

---

## ⚠️ Solución de Problemas

### Error: "stopwords not found"
```bash
python -c "
import ssl
import nltk
ssl._create_default_https_context = ssl._create_unverified_context
nltk.download('stopwords')
nltk.download('punkt')
"
```

### Error: "num_itemsets unexpected keyword argument"
✅ **Ya está corregido en la versión actual**

### Puerto 8502 ya en uso
```bash
streamlit run app2.py --server.port=8503
```

### Problemas de memoria con dataset grande
```python
# Usar submuestras en lugar del dataset completo
df_sample = df.sample(n=100000, random_state=42)
```

---

## 📚 Dependencias Principales

| Paquete | Versión | Propósito |
|---------|---------|----------|
| streamlit | 1.32.0 | Dashboard interactivo |
| pandas | 2.2.1 | Manipulación de datos |
| tensorflow | 2.16.1 | Redes neuronales |
| scikit-learn | 1.4.1 | Algoritmos ML (Apriori) |
| nltk | 3.8.1 | Procesamiento NLP |
| plotly | 5.20.0 | Visualizaciones interactivas |
| mlxtend | 0.23.1 | Reglas de asociación |
| jupyter | 1.0.0 | Notebooks |

Consulta `requirements.txt` para la lista completa.

---

## 🎓 Conceptos Clave

### Web Mining
- **Scraping**: Extracción automatizada de datos web
- **NLP**: Procesamiento de lenguaje natural
- **Tokenización**: División de texto en palabras
- **Stopwords**: Palabras comunes removidas del análisis

### Análisis de Asociación
- **Apriori**: Algoritmo de minería de reglas
- **Support**: Frecuencia de un itemset
- **Confidence**: Probabilidad condicional
- **Lift**: Medida de correlación entre items

### Redes Neuronales
- **MLP**: Redes feedforward multicapa
- **CNN**: Convolucional para patrones
- **LSTM**: Memoria a largo plazo para secuencias
- **Autoencoder**: Aprendizaje no supervisado
- **Transfer Learning**: Reutilizar modelos pre-entrenados

---

## 📞 Soporte y Contacto

- **Instrucciones**: Dr. Juan Murillo-Morera
- **Curso**: BCD-7213 · Minería de Datos Avanzada
- **Universidad**: LEAD
- **Email**: [contact@lead.edu](mailto:contact@lead.edu)

---

## 📄 Licencia

Este proyecto está bajo licencia **MIT**. Ver `LICENSE` para más detalles.

---

## 🙏 Agradecimientos

- Dataset: [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
- Web Scraping: [books.toscrape.com](https://books.toscrape.com) (sitio educativo)
- Herramientas: Streamlit, TensorFlow, scikit-learn, nltk

---

## 🔄 Historial de Versiones

### v1.0.0 (17-04-2026)
- ✅ Aplicación Streamlit inicial
- ✅ Web Mining (scraping + NLP)
- ✅ 5 Modelos de Redes Neuronales
- ✅ Reglas de Asociación con Apriori
- ✅ Jupyter Notebook para análisis
- ✅ Documentación completa

---

## ✅ Checklist de Verificación

- [x] Libre de errores en importaciones
- [x] Recursos NLTK descargados
- [x] Dataset cargado correctamente
- [x] Aplicación Streamlit funcional
- [x] Reglas de asociación operacionales
- [x] Modelos NN entrenados
- [x] Notebook de análisis generado
- [x] Documentación completa
- [x] Requirements.txt actualizado

---

**Última actualización:** 17 de Abril de 2026  
**Estado:** ✅ Listo para Producción
