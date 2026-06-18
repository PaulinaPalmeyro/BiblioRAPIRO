"""
BiblioRAPIRO — vision/detector.py
===================================
Wrapper de YOLO para detección de regiones del libro.

Recibe una imagen de la cámara y devuelve la región recortada
con mayor confianza junto con su clase (tapa, lomo, dorso).

Flujo:
    imagen cámara
        → detectar()
        → región recortada + clase
        → vision/ocr.py

Uso como módulo:
    from vision.detector import detectar

    resultado = detectar(imagen)
    # → {
    #     "region":    numpy array BGR recortado,
    #     "clase":     "tapa",
    #     "confianza": 0.94,
    #     "bbox":      [x1, y1, x2, y2],
    #     "valido":    True,
    #     "error":     None,
    #   }

Uso standalone:
    python vision/detector.py --imagen ruta/imagen.jpg
"""

import cv2
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────

BASE_DIR     = Path(__file__).parent.parent
MODELO_PATH  = BASE_DIR / "modelos" / "yolo_biblirapiro_best.pt"

# Confianza mínima para considerar una detección válida
CONFIANZA_MIN = 0.40

# Clases del modelo — deben coincidir con el data.yaml del entrenamiento
CLASES = {0: "tapa", 1: "lomo", 2: "dorso"}

# ─────────────────────────────────────────────────────────────────────
# INICIALIZACIÓN DEL MODELO (una sola vez)
# ─────────────────────────────────────────────────────────────────────

_modelo        = None
_modelo_cargado = False


def _cargar_modelo():
    """Carga el modelo YOLO en memoria. Se ejecuta solo la primera vez."""
    global _modelo, _modelo_cargado
    if _modelo_cargado:
        return

    if not MODELO_PATH.exists():
        raise FileNotFoundError(
            f"Modelo YOLO no encontrado: {MODELO_PATH}\n"
            "Descargá yolo_biblirapiro_best.pt de Drive y ponelo en modelos/"
        )

    from ultralytics import YOLO
    _modelo = YOLO(str(MODELO_PATH))
    _modelo_cargado = True
    print(f"✅ YOLO cargado desde {MODELO_PATH.name}")


# ─────────────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL
# ─────────────────────────────────────────────────────────────────────

def detectar(imagen: np.ndarray) -> dict:
    """
    Detecta la región del libro en una imagen de cámara.

    Si hay múltiples detecciones, devuelve la de mayor confianza.
    Si no hay detecciones sobre el umbral, devuelve valido=False.

    Args:
        imagen: numpy array BGR (frame de cámara o imagen cargada con cv2)

    Returns:
        dict con:
            region    → numpy array BGR recortado (listo para OCR)
            clase     → "tapa", "lomo" o "dorso"
            confianza → float de la detección YOLO
            bbox      → [x1, y1, x2, y2] en píxeles absolutos
            valido    → False si no se detectó nada útil
            error     → None o mensaje de error
            todas     → lista de todas las detecciones encontradas
    """
    _cargar_modelo()

    resultado_vacio = {
        "region":    None,
        "clase":     None,
        "confianza": 0.0,
        "bbox":      None,
        "valido":    False,
        "error":     None,
        "todas":     [],
    }

    if imagen is None or not isinstance(imagen, np.ndarray) or imagen.size == 0:
        resultado_vacio["error"] = "imagen vacía o inválida"
        return resultado_vacio

    try:
        # Correr inferencia YOLO
        resultados = _modelo.predict(
            source=imagen,
            conf=CONFIANZA_MIN,
            verbose=False,
            device="cpu",    # CPU local — el backend cloud cambia a GPU
        )

        if not resultados or len(resultados[0].boxes) == 0:
            resultado_vacio["error"] = "ninguna detección sobre el umbral"
            return resultado_vacio

        boxes = resultados[0].boxes

        # Construir lista de todas las detecciones
        todas = []
        for i in range(len(boxes)):
            idx_clase  = int(boxes.cls[i].item())
            confianza  = float(boxes.conf[i].item())
            bbox_xyxy  = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
            clase_nombre = CLASES.get(idx_clase, f"clase_{idx_clase}")

            todas.append({
                "clase":     clase_nombre,
                "confianza": round(confianza, 4),
                "bbox":      bbox_xyxy,
            })

        # Ordenar por confianza descendente y tomar la mejor
        todas.sort(key=lambda d: d["confianza"], reverse=True)
        mejor = todas[0]

        # Recortar la región de la imagen original
        x1, y1, x2, y2 = mejor["bbox"]
        h, w = imagen.shape[:2]

        # Clip para no salir de los bordes
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        region = imagen[y1:y2, x1:x2]

        if region.size == 0:
            resultado_vacio["error"] = "región recortada vacía"
            resultado_vacio["todas"] = todas
            return resultado_vacio

        return {
            "region":    region,
            "clase":     mejor["clase"],
            "confianza": mejor["confianza"],
            "bbox":      mejor["bbox"],
            "valido":    True,
            "error":     None,
            "todas":     todas,
        }

    except Exception as e:
        resultado_vacio["error"] = f"error en detección: {str(e)}"
        return resultado_vacio


def detectar_todas(imagen: np.ndarray) -> list:
    """
    Versión alternativa que devuelve TODAS las detecciones válidas
    en vez de solo la mejor.

    Útil cuando hay varios libros en la imagen o queremos combinar
    información de tapa y lomo del mismo libro.

    Returns:
        lista de dicts con region, clase, confianza, bbox por cada detección
    """
    _cargar_modelo()

    if imagen is None or imagen.size == 0:
        return []

    try:
        resultados = _modelo.predict(
            source=imagen,
            conf=CONFIANZA_MIN,
            verbose=False,
            device="cpu",
        )

        if not resultados or len(resultados[0].boxes) == 0:
            return []

        boxes    = resultados[0].boxes
        h, w     = imagen.shape[:2]
        detecciones = []

        for i in range(len(boxes)):
            idx_clase    = int(boxes.cls[i].item())
            confianza    = float(boxes.conf[i].item())
            bbox_xyxy    = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
            clase_nombre = CLASES.get(idx_clase, f"clase_{idx_clase}")

            x1, y1, x2, y2 = bbox_xyxy
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w, x2); y2 = min(h, y2)
            region = imagen[y1:y2, x1:x2]

            if region.size == 0:
                continue

            detecciones.append({
                "region":    region,
                "clase":     clase_nombre,
                "confianza": round(confianza, 4),
                "bbox":      bbox_xyxy,
            })

        detecciones.sort(key=lambda d: d["confianza"], reverse=True)
        return detecciones

    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────
# MODO STANDALONE
# ─────────────────────────────────────────────────────────────────────

def _modo_standalone():
    import argparse, sys

    parser = argparse.ArgumentParser(
        description="Prueba del detector YOLO de BiblioRAPIRO"
    )
    parser.add_argument("--imagen", required=True,
                        help="Ruta a la imagen de prueba")
    parser.add_argument("--guardar", default=None,
                        help="Ruta para guardar imagen con detecciones anotadas")
    args = parser.parse_args()

    img_path = Path(args.imagen)
    if not img_path.exists():
        print(f"Error: no se encontró {img_path}")
        sys.exit(1)

    imagen = cv2.imread(str(img_path))
    if imagen is None:
        print(f"Error: no se pudo leer {img_path}")
        sys.exit(1)

    print(f"\nBiblioRAPIRO — Detector YOLO standalone")
    print(f"─" * 45)
    print(f"Imagen : {img_path.name}")
    print(f"Tamaño : {imagen.shape[1]}x{imagen.shape[0]}px")

    resultado = detectar(imagen)

    if not resultado["valido"]:
        print(f"\n❌ Sin detección: {resultado['error']}")
        sys.exit(0)

    print(f"\nDetecciones encontradas ({len(resultado['todas'])}):")
    for d in resultado["todas"]:
        print(f"  {d['clase']:6s} — confianza {d['confianza']:.3f} — bbox {d['bbox']}")

    print(f"\nMejor detección:")
    print(f"  Clase     : {resultado['clase']}")
    print(f"  Confianza : {resultado['confianza']:.4f}")
    print(f"  Bbox      : {resultado['bbox']}")
    print(f"  Región    : {resultado['region'].shape[1]}x{resultado['region'].shape[0]}px")

    # Guardar imagen anotada si se pidió
    if args.guardar:
        img_anotada = imagen.copy()
        x1, y1, x2, y2 = resultado["bbox"]
        color = {"tapa": (0,255,0), "lomo": (255,165,0), "dorso": (0,0,255)}
        c = color.get(resultado["clase"], (128,128,128))
        cv2.rectangle(img_anotada, (x1,y1), (x2,y2), c, 3)
        label = f"{resultado['clase']} {resultado['confianza']:.2f}"
        cv2.putText(img_anotada, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
        cv2.imwrite(args.guardar, img_anotada)
        print(f"\nImagen anotada guardada en: {args.guardar}")

    # Mostrar región recortada
    region_path = img_path.parent / f"{img_path.stem}_region.jpg"
    cv2.imwrite(str(region_path), resultado["region"])
    print(f"Región recortada guardada en: {region_path}")


if __name__ == "__main__":
    _modo_standalone()