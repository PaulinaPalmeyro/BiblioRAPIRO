"""
BiblioRAPIRO — vision/ocr.py
=============================
Wrapper de EasyOCR integrado con el preprocesamiento de imagen.

Recibe una región recortada y preprocesada por YOLO,
extrae el texto visible y devuelve fragmentos con confianza.

Flujo:
    región recortada (numpy array)
        → preprocesar() de vision/preprocesamiento.py   (ya existente)
        → extraer_texto_ocr()                           (este módulo)
        → fragmentos con texto + confianza

Uso como módulo:
    from vision.ocr import extraer_texto_ocr

    resultado = extraer_texto_ocr(region_recortada, clase="lomo")

Uso standalone:
    python vision/ocr.py --imagen ruta/imagen.jpg --clase lomo
"""

import cv2
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# INICIALIZACIÓN DE EASYOCR (una sola vez al importar)
# ─────────────────────────────────────────────────────────────────────

_reader = None
_reader_cargado = False


def _cargar_reader():
    """Carga EasyOCR en memoria. Se ejecuta solo la primera vez."""
    global _reader, _reader_cargado
    if _reader_cargado:
        return

    import easyocr
    # Español e inglés — los libros universitarios en Argentina
    # pueden tener títulos o autores en ambos idiomas
    _reader = easyocr.Reader(
        ["es", "en"],
        gpu=False,       # False para CPU local; el backend cloud lo cambia a True
        verbose=False,
    )
    _reader_cargado = True
    print("✅ EasyOCR inicializado")


# ─────────────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL
# ─────────────────────────────────────────────────────────────────────

def extraer_texto_ocr(region: np.ndarray, clase: str) -> dict:
    """
    Extrae texto de una región recortada por YOLO.

    Internamente aplica el preprocesamiento de imagen (preprocesar.py)
    antes de pasar la imagen a EasyOCR.

    Args:
        region: numpy array BGR — la región recortada por YOLO
        clase:  "tapa", "lomo" o "dorso" — define el preprocesamiento

    Returns:
        dict con:
            texto_completo   → string con todo el texto detectado
            fragmentos       → lista de {"texto": str, "confianza": float}
            confianza_promedio → float promedio de confianzas
            n_fragmentos     → cantidad de fragmentos detectados
            valido           → False si no se detectó texto útil
            error            → None o mensaje de error
    """
    _cargar_reader()

    resultado_vacio = {
        "texto_completo":    "",
        "fragmentos":        [],
        "confianza_promedio": 0.0,
        "n_fragmentos":      0,
        "valido":            False,
        "error":             None,
    }

    # Validar entrada
    if region is None or not isinstance(region, np.ndarray) or region.size == 0:
        resultado_vacio["error"] = "región vacía o inválida"
        return resultado_vacio

    if clase not in {"tapa", "lomo", "dorso"}:
        resultado_vacio["error"] = f"clase '{clase}' no reconocida"
        return resultado_vacio

    try:
        # ── Paso 1: preprocesamiento de imagen ────────────────────────
        # Importamos acá para evitar importación circular
        from vision.preprocesamiento import preprocesar
        prep = preprocesar(region, clase)

        if not prep["valida"]:
            resultado_vacio["error"] = f"preprocesamiento inválido: {prep['pasos']}"
            return resultado_vacio

        imagen_lista = prep["imagen"]

        # ── Paso 2: OCR con EasyOCR ───────────────────────────────────
        detecciones = _reader.readtext(
            imagen_lista,
            detail=1,           # devuelve bbox + texto + confianza
            paragraph=False,    # un fragmento por línea de texto
            batch_size=4,
        )

        # ── Paso 3: filtrar y construir fragmentos ────────────────────
        fragmentos = []
        for (bbox, texto, confianza) in detecciones:
            texto = texto.strip()
            if not texto or confianza < 0.15:
                # Descartar detecciones con confianza muy baja
                continue
            fragmentos.append({
                "texto":     texto,
                "confianza": round(float(confianza), 4),
            })

        if not fragmentos:
            resultado_vacio["error"] = "ningún fragmento con confianza suficiente"
            return resultado_vacio

        # ── Paso 4: construir texto completo ──────────────────────────
        # Ordenar por confianza descendente para que las palabras más
        # legibles aparezcan primero
        fragmentos.sort(key=lambda f: f["confianza"], reverse=True)

        texto_completo    = " ".join(f["texto"] for f in fragmentos)
        confianza_promedio = round(
            sum(f["confianza"] for f in fragmentos) / len(fragmentos), 4
        )

        return {
            "texto_completo":    texto_completo,
            "fragmentos":        fragmentos,
            "confianza_promedio": confianza_promedio,
            "n_fragmentos":      len(fragmentos),
            "valido":            True,
            "error":             None,
        }

    except Exception as e:
        resultado_vacio["error"] = f"error en OCR: {str(e)}"
        return resultado_vacio


# ─────────────────────────────────────────────────────────────────────
# MODO STANDALONE — prueba con imagen del disco
# ─────────────────────────────────────────────────────────────────────

def _modo_standalone():
    import argparse, sys

    parser = argparse.ArgumentParser(
        description="Prueba del OCR de BiblioRAPIRO"
    )
    parser.add_argument("--imagen", required=True,
                        help="Ruta a la imagen de prueba")
    parser.add_argument("--clase",  required=True,
                        choices=["tapa", "lomo", "dorso"],
                        help="Clase de la región")
    args = parser.parse_args()

    img_path = Path(args.imagen)
    if not img_path.exists():
        print(f"Error: no se encontró {img_path}")
        sys.exit(1)

    imagen = cv2.imread(str(img_path))
    if imagen is None:
        print(f"Error: no se pudo leer {img_path}")
        sys.exit(1)

    print(f"\nBiblioRAPIRO — OCR standalone")
    print(f"─" * 45)
    print(f"Imagen : {img_path.name}")
    print(f"Clase  : {args.clase}")
    print(f"Tamaño : {imagen.shape[1]}x{imagen.shape[0]}px")

    resultado = extraer_texto_ocr(imagen, args.clase)

    if resultado["error"]:
        print(f"\n❌ Error: {resultado['error']}")
        sys.exit(1)

    print(f"\nFragmentos detectados ({resultado['n_fragmentos']}):")
    for f in resultado["fragmentos"]:
        barra = "█" * int(f["confianza"] * 20)
        print(f"  [{f['confianza']:.3f}] {barra:20s} {f['texto']}")

    print(f"\nTexto completo     : {resultado['texto_completo']}")
    print(f"Confianza promedio : {resultado['confianza_promedio']}")

    # Pasar al preprocesador semántico + clasificador
    print(f"\n→ Pasando al clasificador...")
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from clasificador.preprocesar_ocr import preprocesar_ocr
    from clasificador.clasificar      import clasificar_texto

    prep = preprocesar_ocr(resultado["texto_completo"], verbose=True)

    if not prep["valido"]:
        print("❌ Texto insuficiente para clasificar")
        sys.exit(0)

    clf = clasificar_texto(prep["texto_final"])

    print(f"\nResultado final:")
    print(f"  Categoría  : {clf['categoria']}")
    print(f"  Confianza  : {clf['confianza']:.4f} ({clf['confianza']*100:.1f}%)")
    print(f"  Estado     : {clf['estado'].upper()}")

    if clf["estado"] == "seguro":
        print(f"\n  → RAPIRO: luz VERDE 🟢")
    elif clf["estado"] == "dudoso":
        print(f"\n  → RAPIRO: luz AMARILLA 🟡")
    else:
        print(f"\n  → RAPIRO: luz ROJA 🔴")


if __name__ == "__main__":
    _modo_standalone()