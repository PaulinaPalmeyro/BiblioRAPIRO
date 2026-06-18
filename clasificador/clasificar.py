"""
BiblioRAPIRO — clasificador/clasificar.py
==========================================
Módulo de clasificación temática para producción.

Recibe el texto extraído por OCR y devuelve la categoría temática
con su nivel de confianza. Es el punto de integración entre el
pipeline de visión (YOLO + OCR) y el clasificador neuronal.

Uso como módulo (producción):
    from clasificador.clasificar import clasificar_texto

    resultado = clasificar_texto("Python programación algoritmos estructuras")
    # → {
    #     "categoria":   "Informática e Ingeniería en Sistemas",
    #     "confianza":   0.994,
    #     "estado":      "seguro",
    #     "top3":        [("Informática...", 0.994), ("Matemática...", 0.003), ...]
    #   }

Uso standalone (prueba desde consola):
    python clasificador/clasificar.py --texto "derecho civil contratos obligaciones"
"""

import re
import pickle
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE UMBRALES
# ─────────────────────────────────────────────────────────────────────

# Umbral alto: clasificación directa → RAPIRO comunica con luz verde
UMBRAL_SEGURO   = 0.80

# Umbral medio: confianza moderada → consultar LLM como respaldo
UMBRAL_DUDOSO   = 0.50

# Bajo umbral_dudoso: no reconocido → luz roja, revisión humana

# ─────────────────────────────────────────────────────────────────────
# CARGA DEL MODELO (se hace una sola vez al importar el módulo)
# ─────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent

_modelo       = None
_tfidf        = None
_label_enc    = None
_modelo_cargado = False


def _cargar_modelo():
    """Carga los artefactos del modelo en memoria. Se llama una sola vez."""
    global _modelo, _tfidf, _label_enc, _modelo_cargado

    if _modelo_cargado:
        return

    import tensorflow as tf

    modelo_path = BASE_DIR / "modelo_clasificador.keras"
    tfidf_path  = BASE_DIR / "tfidf_vectorizer.pkl"
    le_path     = BASE_DIR / "label_encoder.pkl"

    for path in [modelo_path, tfidf_path, le_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Artefacto no encontrado: {path}\n"
                "Corré primero: python clasificador/entrenar_clasificador.py"
            )

    _modelo = tf.keras.models.load_model(str(modelo_path))

    with open(str(tfidf_path), "rb") as f:
        _tfidf = pickle.load(f)

    with open(str(le_path), "rb") as f:
        _label_enc = pickle.load(f)

    _modelo_cargado = True


# ─────────────────────────────────────────────────────────────────────
# PREPROCESAMIENTO DE TEXTO (igual que en entrenamiento)
# ─────────────────────────────────────────────────────────────────────

def _limpiar_texto(texto: str) -> str:
    """
    Aplica la misma limpieza que se usó durante el entrenamiento.
    Es crítico que sea idéntica para que el TF-IDF funcione igual.
    """
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    texto = texto.replace("|", " ")
    texto = re.sub(r"http\S+", " ", texto)
    texto = re.sub(r"\b\d{9,}\b", " ", texto)
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


# ─────────────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL DE CLASIFICACIÓN
# ─────────────────────────────────────────────────────────────────────

def clasificar_texto(texto_ocr: str) -> dict:
    """
    Clasifica el texto extraído por OCR en una categoría temática.

    Args:
        texto_ocr: string con el texto detectado por EasyOCR.
                   Puede contener errores tipográficos — el modelo
                   fue entrenado para tolerarlos.

    Returns:
        dict con:
            categoria   → nombre de la categoría temática
            confianza   → float 0.0-1.0 (probabilidad softmax)
            estado      → "seguro" | "dudoso" | "no_reconocido"
            top3        → lista de (categoria, confianza) top 3
            texto_usado → texto limpio que se pasó al modelo
            error       → None o mensaje de error si algo falló
    """
    _cargar_modelo()

    # Resultado vacío por defecto
    resultado_vacio = {
        "categoria":   None,
        "confianza":   0.0,
        "estado":      "no_reconocido",
        "top3":        [],
        "texto_usado": "",
        "error":       None,
    }

    # Validar entrada
    if not texto_ocr or not isinstance(texto_ocr, str):
        resultado_vacio["error"] = "texto vacío o inválido"
        return resultado_vacio

    # Limpiar texto
    texto_limpio = _limpiar_texto(texto_ocr)
    if not texto_limpio.strip():
        resultado_vacio["error"] = "texto vacío tras limpieza"
        resultado_vacio["texto_usado"] = texto_limpio
        return resultado_vacio

    # Verificar que hay palabras reconocibles
    palabras = texto_limpio.split()
    if len(palabras) < 2:
        resultado_vacio["error"] = "texto demasiado corto (menos de 2 palabras)"
        resultado_vacio["texto_usado"] = texto_limpio
        return resultado_vacio

    try:
        # Vectorizar con TF-IDF
        vector = _tfidf.transform([texto_limpio]).toarray().astype("float32")

        # Predecir
        probabilidades = _modelo.predict(vector, verbose=0)[0]

        # Índice y confianza de la clase predicha
        idx_pred  = int(np.argmax(probabilidades))
        confianza = float(probabilidades[idx_pred])

        # Nombre de la categoría
        categoria = _label_enc.inverse_transform([idx_pred])[0]

        # Top 3 categorías
        top3_idx = np.argsort(probabilidades)[::-1][:3]
        top3 = [
            (
                _label_enc.inverse_transform([int(i)])[0],
                round(float(probabilidades[i]), 4)
            )
            for i in top3_idx
        ]

        # Determinar estado según umbrales
        if confianza >= UMBRAL_SEGURO:
            estado = "seguro"        # luz verde en RAPIRO
        elif confianza >= UMBRAL_DUDOSO:
            estado = "dudoso"        # luz amarilla, consultar LLM
        else:
            estado = "no_reconocido" # luz roja, revisión humana

        return {
            "categoria":   categoria,
            "confianza":   round(confianza, 4),
            "estado":      estado,
            "top3":        top3,
            "texto_usado": texto_limpio,
            "error":       None,
        }

    except Exception as e:
        resultado_vacio["error"]       = f"error en predicción: {str(e)}"
        resultado_vacio["texto_usado"] = texto_limpio
        return resultado_vacio


def clasificar_desde_fragmentos(fragmentos: list) -> dict:
    """
    Versión alternativa que recibe los fragmentos crudos de EasyOCR
    (lista de dicts con 'texto' y 'confianza') en vez de un string.

    Filtra fragmentos de baja confianza antes de clasificar.
    Esta es la función que llama el pipeline automático después del OCR.

    Args:
        fragmentos: lista de {'texto': str, 'confianza': float}
                    tal como los devuelve extraer_texto_ocr() en vision/ocr.py

    Returns:
        mismo dict que clasificar_texto()
    """
    # Filtrar fragmentos con confianza OCR mayor a 0.2
    # (descartar detecciones muy dudosas del OCR)
    fragmentos_validos = [
        f["texto"] for f in fragmentos
        if isinstance(f, dict)
        and f.get("confianza", 0) >= 0.2
        and f.get("texto", "").strip()
    ]

    if not fragmentos_validos:
        return {
            "categoria":   None,
            "confianza":   0.0,
            "estado":      "no_reconocido",
            "top3":        [],
            "texto_usado": "",
            "error":       "ningún fragmento OCR con confianza suficiente",
        }

    texto_combinado = " ".join(fragmentos_validos)
    return clasificar_texto(texto_combinado)


# ─────────────────────────────────────────────────────────────────────
# MODO STANDALONE — prueba desde consola
# ─────────────────────────────────────────────────────────────────────

def _modo_standalone():
    import argparse, sys

    parser = argparse.ArgumentParser(
        description="Prueba del clasificador BiblioRAPIRO"
    )
    parser.add_argument(
        "--texto", required=True,
        help="Texto a clasificar (simula salida del OCR)"
    )
    args = parser.parse_args()

    print("\nBiblioRAPIRO — Clasificador temático")
    print("─" * 45)
    print(f"Texto ingresado : {args.texto}")

    resultado = clasificar_texto(args.texto)

    print(f"Texto usado     : {resultado['texto_usado']}")
    print(f"\nResultado:")
    print(f"  Categoría     : {resultado['categoria']}")
    print(f"  Confianza     : {resultado['confianza']:.4f} ({resultado['confianza']*100:.1f}%)")
    print(f"  Estado        : {resultado['estado'].upper()}")

    if resultado["estado"] == "seguro":
        print(f"  → RAPIRO: luz VERDE — '{resultado['categoria']}'")
    elif resultado["estado"] == "dudoso":
        print(f"  → RAPIRO: luz AMARILLA — revisar con LLM")
    else:
        print(f"  → RAPIRO: luz ROJA — revisión humana")

    print(f"\n  Top 3 categorías:")
    for cat, conf in resultado["top3"]:
        barra = "█" * int(conf * 30)
        print(f"    {cat[:40]:40s} {conf:.4f} {barra}")

    if resultado["error"]:
        print(f"\n  Error: {resultado['error']}")
        sys.exit(1)


if __name__ == "__main__":
    _modo_standalone()
    