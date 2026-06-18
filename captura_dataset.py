"""
BiblioRAPIRO — Script de captura con anotación automática
==========================================================
Uso:
    python captura_dataset.py

Teclas durante la sesión:
    T  →  captura como TAPA
    L  →  captura como LOMO
    D  →  captura como DORSO
    U  →  deshacer última captura
    S  →  mostrar resumen de capturas actuales
    Q  →  terminar sesión

Requisitos:
    pip install opencv-python ultralytics numpy

El script guarda en:
    datasets/nuestro/images/  →  .jpg
    datasets/nuestro/labels/  →  .txt (formato YOLOv8)
"""

import cv2
import os
import json
import time
import numpy as np
from datetime import datetime
from pathlib import Path

# ── Ultralytics / YOLO base (solo para detección de bounding box automático)
try:
    from ultralytics import YOLO
    YOLO_DISPONIBLE = True
except ImportError:
    YOLO_DISPONIBLE = False
    print("[AVISO] Ultralytics no instalado. Se usará detección por contornos.")

# ══════════════════════════════════════════════════════════
#  CONFIGURACIÓN
# ══════════════════════════════════════════════════════════

CARPETA_SALIDA   = Path("datasets/nuestro")
CARPETA_IMAGENES = CARPETA_SALIDA / "images"
CARPETA_LABELS   = CARPETA_SALIDA / "labels"
ARCHIVO_LOG      = CARPETA_SALIDA / "sesiones.json"

# Clases del proyecto — índice YOLOv8
CLASES = {
    't': ('tapa',  0),
    'l': ('lomo',  1),
    'd': ('dorso', 2),
}

# Clase COCO que corresponde a "book" en YOLOv8 base
COCO_BOOK_CLASS = 73

# Umbral mínimo de confianza para aceptar detección YOLO automática
YOLO_CONFIANZA_MIN = 0.30

# Colores por clase (BGR)
COLORES = {
    'tapa':  (50,  200, 50),   # verde
    'lomo':  (50,  150, 255),  # naranja
    'dorso': (200, 50,  200),  # violeta
    None:    (180, 180, 180),  # gris (sin detección)
}

# ══════════════════════════════════════════════════════════
#  SETUP
# ══════════════════════════════════════════════════════════

def crear_directorios():
    CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)
    CARPETA_LABELS.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Carpetas listas en: {CARPETA_SALIDA.resolve()}")


def cargar_log():
    if ARCHIVO_LOG.exists():
        with open(ARCHIVO_LOG, 'r') as f:
            return json.load(f)
    return {"sesiones": [], "total": {"tapa": 0, "lomo": 0, "dorso": 0}}


def guardar_log(log):
    with open(ARCHIVO_LOG, 'w') as f:
        json.dump(log, f, indent=2, ensure_ascii=False)


def contar_existentes():
    """Cuenta imágenes ya guardadas por clase leyendo los .txt de labels."""
    conteo = {"tapa": 0, "lomo": 0, "dorso": 0}
    nombres_clases = {v[1]: v[0] for v in CLASES.values()}  # {0:'tapa', 1:'lomo', 2:'dorso'}
    if CARPETA_LABELS.exists():
        for txt in CARPETA_LABELS.glob("*.txt"):
            try:
                with open(txt) as f:
                    primera_linea = f.readline().strip()
                    if primera_linea:
                        idx_clase = int(primera_linea.split()[0])
                        clase = nombres_clases.get(idx_clase)
                        if clase:
                            conteo[clase] += 1
            except Exception:
                pass
    return conteo

# ══════════════════════════════════════════════════════════
#  DETECCIÓN DE BOUNDING BOX
# ══════════════════════════════════════════════════════════

def detectar_bbox_yolo(frame, modelo_yolo, clase_hint):
    """
    Usa YOLOv8 base (COCO) para detectar 'book' en el frame.
    Retorna (x_center, y_center, width, height) normalizados [0-1]
    o None si no detecta con suficiente confianza.
    """
    h, w = frame.shape[:2]
    resultados = modelo_yolo(frame, verbose=False)[0]

    mejor_conf = 0
    mejor_bbox = None

    for box in resultados.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        # Aceptar clase 'book' de COCO o cualquier objeto si confianza es alta
        if (cls_id == COCO_BOOK_CLASS or conf > 0.7) and conf > mejor_conf:
            mejor_conf = conf
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # Convertir a formato YOLO normalizado
            xc = ((x1 + x2) / 2) / w
            yc = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            mejor_bbox = (xc, yc, bw, bh)

    if mejor_bbox and mejor_conf >= YOLO_CONFIANZA_MIN:
        return mejor_bbox, mejor_conf, "yolo"
    return None, 0, None


def detectar_bbox_contornos(frame, clase_hint):
    """
    Fallback: detecta el objeto más grande por contornos OpenCV.
    Para 'lomo' busca el rectángulo más alargado.
    Retorna (x_center, y_center, width, height) normalizados.
    """
    h, w = frame.shape[:2]

    gris   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gris, (5, 5), 0)
    bordes = cv2.Canny(blur, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    bordes = cv2.dilate(bordes, kernel, iterations=2)

    contornos, _ = cv2.findContours(bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contornos:
        return bbox_central(h, w), 0, "central"

    # Para lomo: preferir el contorno más alargado (alto >> ancho)
    # Para tapa/dorso: preferir el contorno más grande
    mejor = None
    mejor_score = 0

    for c in contornos:
        area = cv2.contourArea(c)
        if area < (h * w * 0.03):   # ignorar ruido pequeño
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        ratio = bh / bw if bw > 0 else 0

        if clase_hint == 'lomo':
            score = ratio * area   # favorece rectángulos altos y angostos
        else:
            score = area           # favorece el objeto más grande

        if score > mejor_score:
            mejor_score = score
            mejor = (x, y, bw, bh)

    if mejor is None:
        return bbox_central(h, w), 0, "central"

    x, y, bw, bh = mejor
    xc = (x + bw / 2) / w
    yc = (y + bh / 2) / h
    return (xc, yc, bw / w, bh / h), mejor_score, "contorno"


def bbox_central(h, w, margen=0.15):
    """Bounding box fijo centrado como último recurso."""
    return (0.5, 0.5, 1.0 - 2 * margen, 1.0 - 2 * margen)


def obtener_bbox(frame, modelo_yolo, clase_hint):
    """
    Intenta YOLO primero. Si falla, cae a contornos. Si falla, usa central.
    Retorna (bbox_normalizada, metodo_usado, confianza)
    """
    if modelo_yolo is not None:
        bbox, conf, metodo = detectar_bbox_yolo(frame, modelo_yolo, clase_hint)
        if bbox:
            return bbox, metodo, conf

    bbox, score, metodo = detectar_bbox_contornos(frame, clase_hint)
    return bbox, metodo, score

# ══════════════════════════════════════════════════════════
#  DIBUJO EN PANTALLA
# ══════════════════════════════════════════════════════════

def bbox_a_pixeles(bbox, h, w):
    xc, yc, bw, bh = bbox
    x1 = int((xc - bw / 2) * w)
    y1 = int((yc - bh / 2) * h)
    x2 = int((xc + bw / 2) * w)
    y2 = int((yc + bh / 2) * h)
    return x1, y1, x2, y2


def dibujar_overlay(frame, bbox, clase_nombre, metodo, confianza, conteo, ultima_guardada):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    color = COLORES.get(clase_nombre, COLORES[None])

    # Bounding box
    if bbox:
        x1, y1, x2, y2 = bbox_a_pixeles(bbox, h, w)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        # Etiqueta sobre el bbox
        label = f"{clase_nombre or '?'} | {metodo}"
        cv2.rectangle(overlay, (x1, y1 - 22), (x1 + len(label) * 9, y1), color, -1)
        cv2.putText(overlay, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Panel inferior con instrucciones
    panel_h = 110
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (30, 30, 30), -1)

    instrucciones = [
        f"  T=tapa({conteo['tapa']})  L=lomo({conteo['lomo']})  D=dorso({conteo['dorso']})  U=deshacer  S=resumen  Q=salir",
        f"  Deteccion: {metodo or 'ninguna'}   Confianza: {confianza:.2f}" if confianza else "  Deteccion: buscando...",
        f"  Ultima guardada: {ultima_guardada}" if ultima_guardada else "  Ultima guardada: —",
    ]

    for i, txt in enumerate(instrucciones):
        cv2.putText(overlay, txt, (5, h - panel_h + 25 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

    # Mezclar overlay
    resultado = cv2.addWeighted(overlay, 0.92, frame, 0.08, 0)
    return resultado


def mostrar_flash(frame, clase_nombre):
    """Flash verde/color al capturar para feedback visual."""
    color = COLORES.get(clase_nombre, (255, 255, 255))
    flash = frame.copy()
    cv2.rectangle(flash, (0, 0), (frame.shape[1], frame.shape[0]), color, 15)
    return flash

# ══════════════════════════════════════════════════════════
#  GUARDAR IMAGEN Y LABEL
# ══════════════════════════════════════════════════════════

def generar_nombre(clase_nombre):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{clase_nombre}_{timestamp}"


def guardar_captura(frame, bbox, clase_idx, clase_nombre):
    nombre = generar_nombre(clase_nombre)
    ruta_img = CARPETA_IMAGENES / f"{nombre}.jpg"
    ruta_lbl = CARPETA_LABELS  / f"{nombre}.txt"

    # Guardar imagen
    cv2.imwrite(str(ruta_img), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Guardar label YOLOv8: <clase> <xc> <yc> <w> <h>
    xc, yc, bw, bh = bbox
    with open(ruta_lbl, 'w') as f:
        f.write(f"{clase_idx} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    return nombre


def deshacer_ultima(historial):
    if not historial:
        print("[INFO] No hay capturas para deshacer.")
        return None

    nombre = historial.pop()
    ruta_img = CARPETA_IMAGENES / f"{nombre}.jpg"
    ruta_lbl = CARPETA_LABELS   / f"{nombre}.txt"

    eliminados = []
    for ruta in [ruta_img, ruta_lbl]:
        if ruta.exists():
            ruta.unlink()
            eliminados.append(ruta.name)

    print(f"[DESHACER] Eliminados: {', '.join(eliminados)}")
    return nombre

# ══════════════════════════════════════════════════════════
#  LOOP PRINCIPAL
# ══════════════════════════════════════════════════════════

def mostrar_resumen(conteo, historial):
    total = sum(conteo.values())
    print("\n" + "═" * 45)
    print("  RESUMEN DE CAPTURAS ACTUALES")
    print("═" * 45)
    print(f"  Tapa  : {conteo['tapa']:>4} imágenes")
    print(f"  Lomo  : {conteo['lomo']:>4} imágenes")
    print(f"  Dorso : {conteo['dorso']:>4} imágenes")
    print(f"  TOTAL : {total:>4} imágenes")
    print(f"  Guardadas en esta sesión: {len(historial)}")
    print("═" * 45 + "\n")


def main():
    crear_directorios()
    log = cargar_log()
    conteo = contar_existentes()

    print("\n" + "═" * 50)
    print("  BiblioRAPIRO — Captura de dataset")
    print("═" * 50)
    print(f"  Imágenes existentes → {conteo}")
    print("  T=tapa  L=lomo  D=dorso  U=deshacer  S=resumen  Q=salir")
    print("  Consejo: usá fondo blanco y buena iluminación")
    print("═" * 50 + "\n")

    # Cargar YOLO base si está disponible
    modelo_yolo = None
    if YOLO_DISPONIBLE:
        print("[INFO] Cargando YOLOv8-nano base (COCO)...")
        try:
            modelo_yolo = YOLO("yolov8n.pt")  # se descarga automáticamente la primera vez
            print("[OK] YOLO cargado. Detección automática activa.")
        except Exception as e:
            print(f"[AVISO] No se pudo cargar YOLO: {e}. Usando contornos.")

    # Abrir cámara
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la cámara. Verificá que esté conectada.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    historial_sesion = []     # nombres de archivos guardados en esta sesión
    ultima_guardada  = None
    clase_activa     = None   # para mostrar en overlay mientras no se presiona nada
    bbox_actual      = None
    metodo_actual    = None
    confianza_actual = 0

    # Tiempo de throttle para no recalcular YOLO en cada frame (costoso en CPU)
    ultimo_calculo   = 0
    INTERVALO_YOLO   = 0.15  # segundos entre recálculos de bbox

    inicio_sesion = datetime.now().isoformat()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] No se pudo leer frame de la cámara.")
            break

        ahora = time.time()

        # Recalcular bbox cada INTERVALO_YOLO segundos
        if ahora - ultimo_calculo > INTERVALO_YOLO:
            bbox_actual, metodo_actual, confianza_actual = obtener_bbox(
                frame, modelo_yolo, clase_activa
            )
            ultimo_calculo = ahora

        # Dibujar overlay
        frame_display = dibujar_overlay(
            frame, bbox_actual, clase_activa,
            metodo_actual, confianza_actual,
            conteo, ultima_guardada
        )

        cv2.imshow("BiblioRAPIRO — Captura Dataset", frame_display)

        key = cv2.waitKey(1) & 0xFF

        # ── Teclas de captura
        if key in [ord('t'), ord('T'), ord('l'), ord('L'), ord('d'), ord('D')]:
            tecla = chr(key).lower()
            clase_nombre, clase_idx = CLASES[tecla]
            clase_activa = clase_nombre

            # Usar bbox actual o fallback central si no hay ninguno
            bbox_a_guardar = bbox_actual if bbox_actual else bbox_central(*frame.shape[:2])

            nombre = guardar_captura(frame, bbox_a_guardar, clase_idx, clase_nombre)
            historial_sesion.append(nombre)
            conteo[clase_nombre] += 1
            ultima_guardada = f"{clase_nombre} #{conteo[clase_nombre]}"

            # Flash visual de confirmación
            flash = mostrar_flash(frame_display, clase_nombre)
            cv2.imshow("BiblioRAPIRO — Captura Dataset", flash)
            cv2.waitKey(120)

            print(f"[GUARDADO] {clase_nombre:6} | bbox={metodo_actual} | {nombre}.jpg  →  total {clase_nombre}: {conteo[clase_nombre]}")

        # ── Deshacer
        elif key in [ord('u'), ord('U')]:
            nombre_deshecho = deshacer_ultima(historial_sesion)
            if nombre_deshecho:
                # Restar del conteo leyendo el nombre del archivo
                for clase_n, _ in CLASES.values():
                    if nombre_deshecho.startswith(clase_n):
                        conteo[clase_n] = max(0, conteo[clase_n] - 1)
                        break
                ultima_guardada = f"[deshecha] {nombre_deshecho}"

        # ── Resumen
        elif key in [ord('s'), ord('S')]:
            mostrar_resumen(conteo, historial_sesion)

        # ── Salir
        elif key in [ord('q'), ord('Q')]:
            break

    cap.release()
    cv2.destroyAllWindows()

    # ── Resumen final y log
    fin_sesion = datetime.now().isoformat()
    total_sesion = len(historial_sesion)

    mostrar_resumen(conteo, historial_sesion)

    log["sesiones"].append({
        "inicio": inicio_sesion,
        "fin":    fin_sesion,
        "capturas_sesion": total_sesion,
        "archivos": historial_sesion,
    })
    log["total"] = conteo
    guardar_log(log)

    print(f"[FIN] Sesión guardada. {total_sesion} imágenes capturadas en esta sesión.")
    print(f"[FIN] Dataset total → {conteo}")
    print(f"[FIN] Imágenes en: {CARPETA_IMAGENES.resolve()}")


if __name__ == "__main__":
    main()