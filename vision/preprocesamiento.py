"""
BiblioRAPIRO — vision/preprocesamiento.py
==========================================
Preprocesamiento de regiones recortadas por YOLO antes de pasarlas al OCR.

Cada clase detectada por YOLO (tapa, lomo, dorso) requiere tratamiento
diferente porque el texto aparece en orientaciones y condiciones distintas.

Uso como módulo (producción):
    from vision.preprocesamiento import preprocesar
    imagen_lista = preprocesar(region_recortada, clase_detectada)

Uso standalone (prueba con imagen del disco):
    python vision/preprocesamiento.py --imagen ruta/imagen.jpg --clase lomo
"""

import cv2
import numpy as np
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────────────

# Tamaño objetivo al que escalar antes de OCR
# El doble de la entrada mejora la precisión sin consumir demasiada memoria
ESCALA_FACTOR = 2.0

# Tamaño mínimo de lado para considerar una región válida (en píxeles)
# Regiones más chicas que esto probablemente no tienen texto legible
MIN_LADO_PX = 30

# Clases válidas que puede devolver YOLO
CLASES_VALIDAS = {"tapa", "lomo", "dorso"}


# ─────────────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL
# ─────────────────────────────────────────────────────────────────────

def preprocesar(region: np.ndarray, clase: str) -> dict:
    """
    Preprocesa una región recortada por YOLO según su clase.

    Args:
        region: imagen recortada como numpy array BGR (salida de YOLO)
        clase:  "tapa", "lomo" o "dorso"

    Returns:
        dict con:
            "imagen":   numpy array BGR listo para OCR
            "clase":    clase recibida
            "valida":   True si la región tiene tamaño suficiente
            "pasos":    lista de strings describiendo qué se aplicó
    """
    pasos = []

    # ── Validación de entrada ─────────────────────────────────────────
    if region is None or region.size == 0:
        return _resultado_invalido(clase, "región vacía o None")

    if clase not in CLASES_VALIDAS:
        return _resultado_invalido(clase, f"clase '{clase}' no reconocida")

    h, w = region.shape[:2]
    if h < MIN_LADO_PX or w < MIN_LADO_PX:
        return _resultado_invalido(
            clase, f"región demasiado pequeña ({w}x{h}px)"
        )

    img = region.copy()

    # ── Paso 1: Rotación según clase ──────────────────────────────────
    # El lomo tiene el texto rotado 90° (de abajo hacia arriba en la mayoría
    # de los libros en español e inglés). Rotamos para que quede horizontal.
    # Tapa y dorso ya vienen con el texto horizontal.
    if clase == "lomo":
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        pasos.append("rotación 90° (lomo)")
        # Actualizar dimensiones tras la rotación
        h, w = img.shape[:2]

    # ── Paso 2: Escalado ──────────────────────────────────────────────
    # OCR funciona mejor con imágenes más grandes. Escalamos al doble
    # usando interpolación Lanczos que preserva mejor los bordes del texto.
    nuevo_w = int(w * ESCALA_FACTOR)
    nuevo_h = int(h * ESCALA_FACTOR)
    img = cv2.resize(img, (nuevo_w, nuevo_h), interpolation=cv2.INTER_LANCZOS4)
    pasos.append(f"escalado {ESCALA_FACTOR}x → {nuevo_w}x{nuevo_h}px")

    # ── Paso 3: Mejora de contraste con CLAHE ────────────────────────
    # CLAHE (Contrast Limited Adaptive Histogram Equalization) mejora
    # el contraste localmente, útil para texto sobre fondos complejos
    # o tapas con gradientes de color.
    # Operamos en el canal L del espacio LAB para no alterar el color.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    pasos.append("CLAHE (mejora de contraste)")

    # ── Paso 4: Reducción de ruido ────────────────────────────────────
    # fastNlMeansDenoisingColored reduce el ruido de la imagen sin
    # difuminar los bordes del texto. Los parámetros están calibrados
    # para ser suaves y no borrar detalles finos de las letras.
    img = cv2.fastNlMeansDenoisingColored(
        img,
        None,
        h=5,           # fuerza del filtro para canal de luminancia
        hColor=5,      # fuerza del filtro para canales de color
        templateWindowSize=7,
        searchWindowSize=21,
    )
    pasos.append("reducción de ruido (NLM)")

    # ── Paso 5: Nitidez leve (solo para lomo) ────────────────────────
    # El lomo tiene texto muy pequeño y angosto. Un kernel de nitidez
    # suave ayuda a que el OCR distinga mejor los caracteres.
    if clase == "lomo":
        kernel_nitidez = np.array([
            [ 0, -1,  0],
            [-1,  5, -1],
            [ 0, -1,  0]
        ])
        img = cv2.filter2D(img, -1, kernel_nitidez)
        pasos.append("nitidez leve (lomo)")

    return {
        "imagen":  img,
        "clase":   clase,
        "valida":  True,
        "pasos":   pasos,
    }


# ─────────────────────────────────────────────────────────────────────
# UTILIDADES INTERNAS
# ─────────────────────────────────────────────────────────────────────

def _resultado_invalido(clase: str, motivo: str) -> dict:
    """Devuelve un resultado inválido con descripción del problema."""
    return {
        "imagen":  None,
        "clase":   clase,
        "valida":  False,
        "pasos":   [f"INVÁLIDO: {motivo}"],
    }


def recortar_region_yolo(imagen_completa: np.ndarray, bbox: list) -> np.ndarray:
    """
    Recorta la región detectada por YOLO de la imagen completa.

    Args:
        imagen_completa: imagen BGR original de la cámara
        bbox: bounding box en formato YOLO normalizado [x_centro, y_centro, w, h]
              o en píxeles absolutos [x1, y1, x2, y2]

    Returns:
        numpy array BGR de la región recortada
    """
    h_img, w_img = imagen_completa.shape[:2]

    # Detectar si el bbox viene normalizado (valores entre 0 y 1)
    # o en píxeles absolutos
    if all(0.0 <= v <= 1.0 for v in bbox):
        # Formato YOLO normalizado: x_centro, y_centro, ancho, alto
        xc, yc, bw, bh = bbox
        x1 = int((xc - bw / 2) * w_img)
        y1 = int((yc - bh / 2) * h_img)
        x2 = int((xc + bw / 2) * w_img)
        y2 = int((yc + bh / 2) * h_img)
    else:
        # Formato absoluto: x1, y1, x2, y2
        x1, y1, x2, y2 = [int(v) for v in bbox]

    # Clip para no salir de los bordes de la imagen
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w_img, x2)
    y2 = min(h_img, y2)

    return imagen_completa[y1:y2, x1:x2]


# ─────────────────────────────────────────────────────────────────────
# MODO STANDALONE — para probar con imágenes del disco
# ─────────────────────────────────────────────────────────────────────

def _modo_standalone():
    """
    Corre el preprocesamiento sobre una imagen del disco y guarda
    el resultado para inspección visual.

    Uso:
        python vision/preprocesamiento.py --imagen ruta.jpg --clase lomo
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Prueba de preprocesamiento BiblioRAPIRO"
    )
    parser.add_argument(
        "--imagen", required=True,
        help="Ruta a la imagen de prueba"
    )
    parser.add_argument(
        "--clase", required=True, choices=["tapa", "lomo", "dorso"],
        help="Clase de la región (tapa, lomo o dorso)"
    )
    parser.add_argument(
        "--salida", default=None,
        help="Ruta donde guardar la imagen procesada (opcional)"
    )
    args = parser.parse_args()

    # Cargar imagen
    img_path = Path(args.imagen)
    if not img_path.exists():
        print(f"Error: no se encontró la imagen en {img_path}")
        sys.exit(1)

    imagen = cv2.imread(str(img_path))
    if imagen is None:
        print(f"Error: no se pudo leer la imagen {img_path}")
        sys.exit(1)

    print(f"\nImagen cargada: {img_path.name}")
    print(f"Tamaño original: {imagen.shape[1]}x{imagen.shape[0]}px")
    print(f"Clase: {args.clase}")
    print()

    # Aplicar preprocesamiento
    resultado = preprocesar(imagen, args.clase)

    if not resultado["valida"]:
        print(f"Región inválida: {resultado['pasos']}")
        sys.exit(1)

    print("Pasos aplicados:")
    for paso in resultado["pasos"]:
        print(f"  → {paso}")

    img_procesada = resultado["imagen"]
    print(f"\nTamaño final: {img_procesada.shape[1]}x{img_procesada.shape[0]}px")

    # Mostrar comparación lado a lado si hay display disponible
    # o guardar en disco si se especificó salida
    if args.salida:
        salida_path = Path(args.salida)
    else:
        salida_path = img_path.parent / f"{img_path.stem}_procesada{img_path.suffix}"

    # Redimensionar original al mismo alto que el procesado para comparar
    h_proc = img_procesada.shape[0]
    escala = h_proc / imagen.shape[0]
    w_orig_rescaled = int(imagen.shape[1] * escala)
    orig_resized = cv2.resize(imagen, (w_orig_rescaled, h_proc))

    # Crear imagen comparativa: original | procesada
    separador = np.ones((h_proc, 10, 3), dtype=np.uint8) * 128
    comparacion = np.hstack([orig_resized, separador, img_procesada])

    cv2.imwrite(str(salida_path), comparacion)
    print(f"\nComparación guardada en: {salida_path}")
    print("(izquierda: original | derecha: procesada)")


if __name__ == "__main__":
    _modo_standalone()