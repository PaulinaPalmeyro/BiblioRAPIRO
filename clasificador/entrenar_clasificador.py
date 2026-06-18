"""
BiblioRAPIRO — clasificador/entrenar_clasificador.py
=====================================================
Red neuronal desde cero para clasificación temática de libros.
Versión 2 — arquitectura reducida + pesos por clase + data augmentation.

Uso:
    python clasificador/entrenar_clasificador.py
"""

import os
import re
import pickle
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ─────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────

BASE_DIR     = Path(__file__).parent
DATASET_PATH = BASE_DIR / "dataset" / "dataset_biblirapiro.csv"
SALIDA_DIR   = BASE_DIR

SEED          = 42
SPLIT_VAL     = 0.15
SPLIT_TEST    = 0.15
MAX_FEATURES  = 6000    # reducido de 8000 — menos features = menos overfitting
EPOCHS        = 100
BATCH_SIZE    = 16      # reducido de 32 — más actualizaciones por época
LEARNING_RATE = 0.0005  # más conservador desde el inicio
MIN_CONFIANZA = 0.6

# Cuántas veces augmentar el texto de cada registro
# 1 = dataset original + 1 versión augmentada por registro
AUGMENT_FACTOR = 2

tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ─────────────────────────────────────────────────────────────────────
# PASO 1 — CARGAR Y VALIDAR
# ─────────────────────────────────────────────────────────────────────

print("═" * 55)
print("BiblioRAPIRO — Clasificador v2 (arquitectura ajustada)")
print("═" * 55)

print(f"\n[1/8] Cargando dataset...")
df = pd.read_csv(str(DATASET_PATH))
df = df[df["confianza_categoria"] >= MIN_CONFIANZA].copy()
df = df.dropna(subset=["texto_para_clasificar", "categoria"])

print(f"      Registros          : {len(df)}")
print(f"      Distribución por categoría:")
dist = df["categoria"].value_counts()
for cat, n in dist.items():
    print(f"        {cat[:45]:45s} {n:4d}")


# ─────────────────────────────────────────────────────────────────────
# PASO 2 — LIMPIEZA DE TEXTO
# ─────────────────────────────────────────────────────────────────────

print(f"\n[2/8] Limpiando texto...")

def limpiar_texto(texto: str) -> str:
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    texto = texto.replace("|", " ")
    texto = re.sub(r"http\S+", " ", texto)
    texto = re.sub(r"\b\d{9,}\b", " ", texto)
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

df["texto_limpio"] = df["texto_para_clasificar"].apply(limpiar_texto)
df = df[df["texto_limpio"].str.strip() != ""]
print(f"      Registros tras limpieza: {len(df)}")


# ─────────────────────────────────────────────────────────────────────
# PASO 3 — DATA AUGMENTATION
# ─────────────────────────────────────────────────────────────────────
# Técnica simple: mezclar el orden de las palabras del texto.
# Simula que el OCR captura palabras en distinto orden
# (ej: título partido, palabras del lomo leídas de abajo a arriba).
# Esto expande el dataset sin inventar información.

print(f"\n[3/8] Data augmentation (mezcla de palabras x{AUGMENT_FACTOR})...")

def augmentar_texto(texto: str) -> str:
    """Mezcla aleatoriamente las palabras del texto."""
    palabras = texto.split()
    if len(palabras) < 4:
        return texto
    random.shuffle(palabras)
    return " ".join(palabras)

filas_aug = []
for _, row in df.iterrows():
    for _ in range(AUGMENT_FACTOR):
        fila_nueva = row.copy()
        fila_nueva["texto_limpio"] = augmentar_texto(row["texto_limpio"])
        filas_aug.append(fila_nueva)

df_aug = pd.concat([df, pd.DataFrame(filas_aug)], ignore_index=True)
print(f"      Dataset original   : {len(df)}")
print(f"      Dataset aumentado  : {len(df_aug)}")


# ─────────────────────────────────────────────────────────────────────
# PASO 4 — CODIFICACIÓN Y VECTORIZACIÓN
# ─────────────────────────────────────────────────────────────────────

print(f"\n[4/8] Codificando etiquetas y vectorizando...")

label_enc = LabelEncoder()
y_all = label_enc.fit_transform(df_aug["categoria"])
n_clases = len(label_enc.classes_)

print(f"      Clases ({n_clases}):")
for i, cls in enumerate(label_enc.classes_):
    print(f"        {i:2d} → {cls}")

X_texto = df_aug["texto_limpio"].values

# Split estratificado sobre dataset aumentado
X_temp, X_test, y_temp, y_test = train_test_split(
    X_texto, y_all,
    test_size=SPLIT_TEST,
    random_state=SEED,
    stratify=y_all,
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=SPLIT_VAL / (1 - SPLIT_TEST),
    random_state=SEED,
    stratify=y_temp,
)

print(f"\n      Train : {len(X_train)}")
print(f"      Val   : {len(X_val)}")
print(f"      Test  : {len(X_test)}")

# TF-IDF sobre el train aumentado
tfidf = TfidfVectorizer(
    max_features=MAX_FEATURES,
    sublinear_tf=True,
    ngram_range=(1, 2),
    min_df=2,
    analyzer="word",
)

X_train_vec = tfidf.fit_transform(X_train).toarray().astype(np.float32)
X_val_vec   = tfidf.transform(X_val).toarray().astype(np.float32)
X_test_vec  = tfidf.transform(X_test).toarray().astype(np.float32)

print(f"      Features TF-IDF   : {X_train_vec.shape[1]}")

y_train_oh = keras.utils.to_categorical(y_train, n_clases)
y_val_oh   = keras.utils.to_categorical(y_val,   n_clases)
y_test_oh  = keras.utils.to_categorical(y_test,  n_clases)


# ─────────────────────────────────────────────────────────────────────
# PASO 5 — PESOS POR CLASE
# ─────────────────────────────────────────────────────────────────────
# Las clases con menos ejemplos (Biología, Matemática, Ingeniería Civil)
# reciben mayor peso en la loss para que la red las penalice más
# cuando falla en ellas.

print(f"\n[5/8] Calculando pesos por clase...")

pesos_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train,
)
pesos_dict = {i: float(p) for i, p in enumerate(pesos_array)}

print(f"      Pesos asignados:")
for idx, peso in pesos_dict.items():
    print(f"        {label_enc.classes_[idx][:40]:40s} → {peso:.3f}")


# ─────────────────────────────────────────────────────────────────────
# PASO 6 — CONSTRUIR RED NEURONAL (arquitectura reducida)
# ─────────────────────────────────────────────────────────────────────
# Cambios respecto a v1:
#   - Capa 1: 256 → 64   (reducción drástica de parámetros)
#   - Capa 2: 256 → 128  (más chica)
#   - Capa 3: 128 → 64   (más chica)
#   - Dropout aumentado: 0.4/0.3/0.2 → 0.5/0.4/0.3
#   - L2 regularization en todas las capas densas
# Total params v1: 616K → v2: ~110K

print(f"\n[6/8] Construyendo red neuronal v2...")

L2 = 1e-4  # regularización L2 para penalizar pesos grandes

def construir_modelo(input_dim: int, n_clases: int) -> keras.Model:
    entradas = keras.Input(shape=(input_dim,), name="tfidf_input")

    # Capa 1 — proyección inicial compacta
    x = layers.Dense(
        64,
        kernel_regularizer=keras.regularizers.l2(L2),
        name="proyeccion"
    )(entradas)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Activation("relu", name="relu_1")(x)
    x = layers.Dropout(0.5, name="drop_1")(x)

    # Capa 2 — extracción de patrones
    x = layers.Dense(
        128,
        kernel_regularizer=keras.regularizers.l2(L2),
        name="patron_1"
    )(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Activation("relu", name="relu_2")(x)
    x = layers.Dropout(0.4, name="drop_2")(x)

    # Capa 3 — refinamiento
    x = layers.Dense(
        64,
        kernel_regularizer=keras.regularizers.l2(L2),
        name="patron_2"
    )(x)
    x = layers.BatchNormalization(name="bn_3")(x)
    x = layers.Activation("relu", name="relu_3")(x)
    x = layers.Dropout(0.3, name="drop_3")(x)

    # Salida
    salidas = layers.Dense(
        n_clases,
        activation="softmax",
        name="clasificacion"
    )(x)

    modelo = keras.Model(
        inputs=entradas,
        outputs=salidas,
        name="BiblioRAPIRO_Clasificador_v2"
    )
    return modelo

modelo = construir_modelo(X_train_vec.shape[1], n_clases)
modelo.summary()

modelo.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)


# ─────────────────────────────────────────────────────────────────────
# PASO 7 — ENTRENAR
# ─────────────────────────────────────────────────────────────────────

print(f"\n[7/8] Entrenando...")
print(f"      Épocas máx  : {EPOCHS}")
print(f"      Batch size  : {BATCH_SIZE}")
print(f"      LR inicial  : {LEARNING_RATE}")

callbacks = [
    # Para cuando val_accuracy no mejore en 20 épocas
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=20,
        restore_best_weights=True,
        verbose=1,
    ),
    # Reducir LR si val_loss se estanca
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1,
    ),
    # Guardar mejor modelo
    keras.callbacks.ModelCheckpoint(
        filepath=str(SALIDA_DIR / "modelo_clasificador_best.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=0,
    ),
]

historia = modelo.fit(
    X_train_vec, y_train_oh,
    validation_data=(X_val_vec, y_val_oh),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=pesos_dict,   # pesos por clase
    callbacks=callbacks,
    verbose=1,
)

print("\n      Entrenamiento finalizado")
epocas_reales = len(historia.history["loss"])
mejor_epoca   = np.argmax(historia.history["val_accuracy"]) + 1
mejor_val_acc = max(historia.history["val_accuracy"])
print(f"      Épocas entrenadas  : {epocas_reales}")
print(f"      Mejor época        : {mejor_epoca}")
print(f"      Mejor val_accuracy : {mejor_val_acc:.4f} ({mejor_val_acc*100:.1f}%)")


# ─────────────────────────────────────────────────────────────────────
# PASO 8 — EVALUAR, GUARDAR Y REPORTAR
# ─────────────────────────────────────────────────────────────────────

print(f"\n[8/8] Evaluando y guardando...")

loss_test, acc_test = modelo.evaluate(X_test_vec, y_test_oh, verbose=0)
y_pred_prob = modelo.predict(X_test_vec, verbose=0)
y_pred      = np.argmax(y_pred_prob, axis=1)
confianzas  = np.max(y_pred_prob, axis=1)

reporte = classification_report(
    y_test, y_pred,
    target_names=label_enc.classes_,
    digits=3,
)
print(f"\n      Accuracy test : {acc_test:.4f} ({acc_test*100:.1f}%)")
print(f"\n      Reporte por categoría:")
print(reporte)

# Distribución de confianza
print(f"      Distribución de confianza en test:")
print(f"        ≥ 0.8  : {(confianzas >= 0.8).sum()} ({100*(confianzas >= 0.8).mean():.1f}%) → clasificación directa")
print(f"        0.5-0.8: {((confianzas >= 0.5) & (confianzas < 0.8)).sum()} → revisar con LLM")
print(f"        < 0.5  : {(confianzas < 0.5).sum()} → revisión humana")

# Guardar artefactos
modelo.save(str(SALIDA_DIR / "modelo_clasificador.keras"))

with open(str(SALIDA_DIR / "tfidf_vectorizer.pkl"), "wb") as f:
    pickle.dump(tfidf, f)

with open(str(SALIDA_DIR / "label_encoder.pkl"), "wb") as f:
    pickle.dump(label_enc, f)

with open(str(SALIDA_DIR / "reporte_clasificacion.txt"), "w", encoding="utf-8") as f:
    f.write("BiblioRAPIRO — Clasificador v2\n")
    f.write("=" * 55 + "\n")
    f.write(f"Accuracy test : {acc_test:.4f}\n")
    f.write(f"Épocas        : {epocas_reales} (mejor: {mejor_epoca})\n\n")
    f.write(reporte)

# Curvas
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(historia.history["loss"],     label="train")
axes[0].plot(historia.history["val_loss"], label="val")
axes[0].axvline(mejor_epoca - 1, color="red", linestyle="--", alpha=0.5, label=f"mejor época {mejor_epoca}")
axes[0].set_title("Loss")
axes[0].set_xlabel("Época")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(historia.history["accuracy"],     label="train")
axes[1].plot(historia.history["val_accuracy"], label="val")
axes[1].axvline(mejor_epoca - 1, color="red", linestyle="--", alpha=0.5, label=f"mejor época {mejor_epoca}")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("Época")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle("BiblioRAPIRO — Clasificador v2", fontsize=13)
plt.tight_layout()
plt.savefig(str(SALIDA_DIR / "metricas_entrenamiento.png"), dpi=150)
plt.close()

print(f"\n      Artefactos guardados en {SALIDA_DIR}")
print("\n" + "═" * 55)
print("RESUMEN FINAL")
print("═" * 55)
print(f"  Accuracy test     : {acc_test*100:.1f}%")
print(f"  Épocas entrenadas : {epocas_reales}")
print(f"  Mejor época       : {mejor_epoca}")
print(f"  Parámetros red    : {modelo.count_params():,}")