"""
BiblioRAPIRO — pipeline.py (versión 2)
=======================================
Pipeline completo con motor de inferencia y confirmación humana.

Captura: botón en pantalla (click) o ESPACIO

Flujo de confirmación:
    1. Sistema clasifica y MUESTRA resultado (no guarda aún)
    2. Usuario tiene 15 segundos para:
       ENTER / botón CONFIRMAR → guarda en catálogo → luz verde
       BACKSPACE / botón CORREGIR → muestra 10 categorías → elige → guarda corrección
       ESC / botón DESCARTAR / timeout → descarta sin guardar

Uso:
    python pipeline.py --imagen ruta/imagen.jpg
    python pipeline.py --camara
"""

import cv2
import numpy as np
import time
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# CATEGORÍAS
# ─────────────────────────────────────────────────────────────────────

CATEGORIAS = [
    "Informática e Ingeniería en Sistemas",
    "Administración y Ciencias Económicas",
    "Derecho",
    "Medicina y Ciencias de la Salud",
    "Ingeniería Civil y Arquitectura",
    "Psicología y Ciencias Sociales",
    "Matemática y Estadística",
    "Física y Química",
    "Literatura y Humanidades",
    "Biología y Medio Ambiente",
]

TIMEOUT_CONFIRMACION = 15

# Colores BGR
COLOR_VERDE    = (0, 220, 0)
COLOR_AMARILLO = (0, 200, 255)
COLOR_ROJO     = (0, 0, 220)
COLOR_GRIS     = (160, 160, 160)
COLOR_BLANCO   = (255, 255, 255)
COLOR_NEGRO    = (0, 0, 0)
COLOR_FONDO    = (30, 30, 30)
COLOR_BOTON    = (60, 60, 60)
COLOR_BOTON_HOVER = (90, 90, 90)

VENTANA = "BiblioRAPIRO"
ANCHO   = 900
ALTO    = 600


# ─────────────────────────────────────────────────────────────────────
# PIPELINE BASE
# ─────────────────────────────────────────────────────────────────────

def procesar_imagen(imagen: np.ndarray) -> dict:
    resultado_vacio = {
        "categoria": None, "confianza": 0.0,
        "estado": "no_reconocido", "clase_yolo": None,
        "confianza_yolo": 0.0, "texto_ocr": "",
        "texto_procesado": "", "top3": [],
        "error": None, "pasos_ok": [],
    }

    from vision.detector import detectar
    det = detectar(imagen)
    if not det["valido"]:
        resultado_vacio["error"] = f"YOLO: {det['error']}"
        return resultado_vacio
    resultado_vacio["pasos_ok"].append("yolo")

    from vision.ocr import extraer_texto_ocr
    ocr = extraer_texto_ocr(det["region"], det["clase"])
    if not ocr["valido"]:
        resultado_vacio.update({
            "clase_yolo": det["clase"],
            "confianza_yolo": det["confianza"],
            "error": f"OCR: {ocr['error']}",
        })
        return resultado_vacio
    resultado_vacio["pasos_ok"].append("ocr")

    from clasificador.preprocesar_ocr import preprocesar_ocr
    prep = preprocesar_ocr(ocr["texto_completo"])
    if not prep["valido"]:
        resultado_vacio.update({
            "clase_yolo": det["clase"],
            "confianza_yolo": det["confianza"],
            "texto_ocr": ocr["texto_completo"],
            "error": "preprocesamiento: texto insuficiente",
        })
        return resultado_vacio
    resultado_vacio["pasos_ok"].append("preprocesamiento_semantico")

    from clasificador.clasificar import clasificar_texto
    clf = clasificar_texto(prep["texto_final"])
    if clf["error"]:
        resultado_vacio.update({
            "clase_yolo": det["clase"],
            "confianza_yolo": det["confianza"],
            "texto_ocr": ocr["texto_completo"],
            "texto_procesado": prep["texto_final"],
            "error": f"clasificador: {clf['error']}",
        })
        return resultado_vacio
    resultado_vacio["pasos_ok"].append("clasificacion")

    return {
        "categoria": clf["categoria"],
        "confianza": clf["confianza"],
        "estado": clf["estado"],
        "clase_yolo": det["clase"],
        "confianza_yolo": det["confianza"],
        "texto_ocr": ocr["texto_completo"],
        "texto_procesado": prep["texto_final"],
        "top3": clf["top3"],
        "error": None,
        "pasos_ok": resultado_vacio["pasos_ok"],
    }


# ─────────────────────────────────────────────────────────────────────
# UTILIDADES DE RENDERIZADO
# ─────────────────────────────────────────────────────────────────────

def _crear_canvas() -> np.ndarray:
    canvas = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
    canvas[:] = COLOR_FONDO
    return canvas


def _texto(img, texto, x, y, color=COLOR_BLANCO, escala=0.6, grosor=1):
    cv2.putText(img, str(texto), (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def _texto_multilinea(img, texto, x, y, color, escala, max_chars, interlinea=22):
    """Parte un texto largo en líneas y las dibuja."""
    palabras = texto.split()
    linea    = ""
    y_actual = y
    for palabra in palabras:
        prueba = linea + " " + palabra if linea else palabra
        if len(prueba) > max_chars:
            _texto(img, linea, x, y_actual, color, escala)
            y_actual += interlinea
            linea     = palabra
        else:
            linea = prueba
    if linea:
        _texto(img, linea, x, y_actual, color, escala)
    return y_actual + interlinea


def _barra_progreso(img, progreso, x, y, ancho, alto, color):
    cv2.rectangle(img, (x, y), (x + ancho, y + alto), COLOR_GRIS, 1)
    fill = int(ancho * max(0.0, progreso))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + alto), color, -1)


def _foto_redimensionada(frame, max_w, max_h):
    h, w = frame.shape[:2]
    escala = min(max_w / w, max_h / h)
    nw, nh = int(w * escala), int(h * escala)
    return cv2.resize(frame, (nw, nh)), nw, nh


# ─────────────────────────────────────────────────────────────────────
# SISTEMA DE BOTONES
# ─────────────────────────────────────────────────────────────────────

class Boton:
    """Botón clickeable en la interfaz OpenCV."""

    def __init__(self, x, y, ancho, alto, texto, color_normal,
                 color_hover=None, color_texto=COLOR_BLANCO):
        self.x             = x
        self.y             = y
        self.ancho         = ancho
        self.alto          = alto
        self.texto         = texto
        self.color_normal  = color_normal
        self.color_hover   = color_hover or color_normal
        self.color_texto   = color_texto
        self._hover        = False

    def actualizar_hover(self, mx, my):
        self._hover = (self.x <= mx <= self.x + self.ancho and
                       self.y <= my <= self.y + self.alto)

    def fue_clickeado(self, mx, my) -> bool:
        return (self.x <= mx <= self.x + self.ancho and
                self.y <= my <= self.y + self.alto)

    def dibujar(self, img):
        color = self.color_hover if self._hover else self.color_normal
        cv2.rectangle(img, (self.x, self.y),
                      (self.x + self.ancho, self.y + self.alto), color, -1)
        cv2.rectangle(img, (self.x, self.y),
                      (self.x + self.ancho, self.y + self.alto),
                      COLOR_BLANCO, 1)
        # Centrar texto en el botón
        (tw, th), _ = cv2.getTextSize(self.texto,
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tx = self.x + (self.ancho - tw) // 2
        ty = self.y + (self.alto + th) // 2
        cv2.putText(img, self.texto, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    self.color_texto, 2, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────
# PANTALLAS
# ─────────────────────────────────────────────────────────────────────

def _pantalla_en_vivo(frame: np.ndarray,
                       boton_capturar: Boton) -> np.ndarray:
    """
    Pantalla 1 — Feed de cámara en vivo con botón CAPTURAR.
    El feed ocupa la mayor parte de la pantalla.
    El botón está en la franja inferior.
    """
    canvas = _crear_canvas()

    # Feed de cámara — ocupa casi toda la pantalla
    foto, fw, fh = _foto_redimensionada(frame, ANCHO, ALTO - 80)
    x_off = (ANCHO - fw) // 2
    canvas[0:fh, x_off:x_off + fw] = foto

    # Franja inferior oscura
    cv2.rectangle(canvas, (0, ALTO - 75), (ANCHO, ALTO), (20, 20, 20), -1)

    # Texto de instrucción
    _texto(canvas, "Posiciona el libro frente a la camara",
           15, ALTO - 50, COLOR_GRIS, 0.5)
    _texto(canvas, "Presiona CAPTURAR o ESPACIO cuando estes listo",
           15, ALTO - 25, COLOR_GRIS, 0.45)

    # Botón
    boton_capturar.dibujar(canvas)

    # Logo pequeño
    _texto(canvas, "BiblioRAPIRO", 10, 22, COLOR_BLANCO, 0.6, 2)

    return canvas


def _pantalla_procesando(frame_capturado: np.ndarray) -> np.ndarray:
    """Pantalla 2 — Foto capturada + spinner de procesamiento."""
    canvas = _crear_canvas()

    foto, fw, fh = _foto_redimensionada(frame_capturado, 420, 480)
    x_off = max(0, (ANCHO // 2 - fw) // 2)
    y_off = max(0, (ALTO - fh) // 2)
    canvas[y_off:y_off + fh, x_off:x_off + fw] = foto

    # Panel derecho
    px = ANCHO // 2 + 20
    _texto(canvas, "BiblioRAPIRO", px, 60, COLOR_BLANCO, 0.75, 2)
    _texto(canvas, "Procesando...", px, 120, COLOR_AMARILLO, 0.8, 2)

    pasos = ["Detectando libro...", "Leyendo texto...",
             "Clasificando...", "Generando resultado..."]
    t = int(time.time() * 1.5) % len(pasos)
    for i, paso in enumerate(pasos):
        color = COLOR_VERDE if i < t else \
                COLOR_AMARILLO if i == t else COLOR_GRIS
        prefijo = "✓ " if i < t else "▶ " if i == t else "  "
        _texto(canvas, prefijo + paso, px, 180 + i * 35, color, 0.5)

    return canvas


def _pantalla_resultado(frame_capturado: np.ndarray,
                         decision,
                         tiempo_restante: float,
                         botones: dict) -> np.ndarray:
    """
    Pantalla 3 — Resultado con timer y tres botones:
    CONFIRMAR | CORREGIR | DESCARTAR
    """
    canvas = _crear_canvas()

    # Foto a la izquierda
    foto, fw, fh = _foto_redimensionada(frame_capturado, 400, 460)
    canvas[20:20 + fh, 15:15 + fw] = foto

    # Color según acción
    COLOR_ACCION = {
        "luz_verde":    COLOR_VERDE,
        "luz_amarilla": COLOR_AMARILLO,
        "luz_roja":     COLOR_ROJO,
        "reposicionar": COLOR_ROJO,
    }.get(decision.accion, COLOR_GRIS)

    # Panel derecho
    px   = fw + 30
    pw   = ANCHO - px - 10

    _texto(canvas, "BiblioRAPIRO", px, 35, COLOR_BLANCO, 0.7, 2)

    # Badge de estado
    etiqueta = {
        "luz_verde":    "CLASIFICADO",
        "luz_amarilla": "REQUIERE REVISION",
        "luz_roja":     "NO RECONOCIDO",
        "reposicionar": "REPOSICIONAR",
    }.get(decision.accion, decision.accion.upper())
    cv2.rectangle(canvas, (px, 48), (px + pw, 76), COLOR_ACCION, -1)
    _texto(canvas, etiqueta, px + 8, 68, COLOR_NEGRO, 0.52, 2)

    # Categoría
    _texto(canvas, "Categoria:", px, 100, COLOR_GRIS, 0.48)
    cat = decision.categoria or "No identificado"
    y_cat = _texto_multilinea(canvas, cat, px, 122,
                               COLOR_BLANCO, 0.65, 28)

    # Confianza
    _texto(canvas, f"Confianza: {decision.confianza:.1%}",
           px, y_cat + 5, COLOR_ACCION, 0.58)
    _texto(canvas, f"Fuente: {decision.fuente}",
           px, y_cat + 28, COLOR_GRIS, 0.48)

    # Mensaje
    _texto(canvas, "Mensaje:", px, y_cat + 60, COLOR_GRIS, 0.48)
    _texto_multilinea(canvas, decision.mensaje,
                      px, y_cat + 80, COLOR_BLANCO, 0.47, 38, 20)

    # Timer
    y_timer = ALTO - 110
    progreso    = tiempo_restante / TIMEOUT_CONFIRMACION
    color_timer = COLOR_VERDE if progreso > 0.5 else \
                  COLOR_AMARILLO if progreso > 0.25 else COLOR_ROJO
    _barra_progreso(canvas, progreso, px, y_timer, pw, 10, color_timer)
    _texto(canvas, f"{tiempo_restante:.0f}s restantes",
           px, y_timer + 24, color_timer, 0.45)

    # Botones
    for boton in botones.values():
        boton.dibujar(canvas)

    # Atajos de teclado
    _texto(canvas, "ENTER=Confirmar  BACKSPACE=Corregir  ESC=Descartar",
           15, ALTO - 8, COLOR_GRIS, 0.38)

    return canvas


def _pantalla_categorias(frame_capturado: np.ndarray,
                          seleccion: int | None,
                          tiempo_restante: float,
                          botones_cat: list,
                          boton_confirmar: Boton,
                          boton_cancelar: Boton) -> np.ndarray:
    """
    Pantalla 4 — Grilla de 10 categorías como botones clickeables.
    La categoría seleccionada se resalta. Botones CONFIRMAR y CANCELAR.
    """
    canvas = _crear_canvas()

    # Foto pequeña arriba derecha
    foto, fw, fh = _foto_redimensionada(frame_capturado, 200, 150)
    canvas[10:10 + fh, ANCHO - fw - 10:ANCHO - 10] = foto

    _texto(canvas, "Selecciona la categoria correcta",
           15, 35, COLOR_BLANCO, 0.7, 2)
    _texto(canvas, "Click en una categoria o usa las teclas 1-9, 0",
           15, 58, COLOR_GRIS, 0.45)

    # Botones de categoría
    for i, boton in enumerate(botones_cat):
        es_sel = (seleccion == i)
        if es_sel:
            # Resaltar seleccionada
            cv2.rectangle(canvas,
                          (boton.x - 2, boton.y - 2),
                          (boton.x + boton.ancho + 2, boton.y + boton.alto + 2),
                          COLOR_AMARILLO, 3)
        boton.dibujar(canvas)

    # Timer
    y_timer = ALTO - 55
    progreso    = tiempo_restante / TIMEOUT_CONFIRMACION
    color_timer = COLOR_VERDE if progreso > 0.5 else \
                  COLOR_AMARILLO if progreso > 0.25 else COLOR_ROJO
    _barra_progreso(canvas, progreso, 15, y_timer, ANCHO - 30, 8, color_timer)
    _texto(canvas, f"{tiempo_restante:.0f}s", ANCHO - 45, y_timer + 20,
           color_timer, 0.45)

    boton_confirmar.dibujar(canvas)
    boton_cancelar.dibujar(canvas)

    _texto(canvas, "ENTER=Confirmar  ESC=Cancelar",
           15, ALTO - 8, COLOR_GRIS, 0.38)

    return canvas


def _pantalla_flash(categoria: str, fue_correccion: bool) -> np.ndarray:
    """Pantalla breve de confirmación tras guardar."""
    canvas = _crear_canvas()
    color  = COLOR_AMARILLO if fue_correccion else COLOR_VERDE
    titulo = "CORREGIDO Y APRENDIDO" if fue_correccion else "CONFIRMADO"

    cv2.rectangle(canvas, (40, 160), (ANCHO - 40, ALTO - 160), color, 3)
    _texto(canvas, titulo, 80, 230, color, 0.9, 3)
    _texto_multilinea(canvas, categoria, 80, 285, COLOR_BLANCO, 0.7, 42)

    if fue_correccion:
        _texto(canvas, "La proxima vez lo reconocere correctamente.",
               80, 370, COLOR_GRIS, 0.5)

    _texto(canvas, "Preparado para el siguiente libro...",
           80, 430, COLOR_GRIS, 0.48)
    return canvas


def _pantalla_descartado() -> np.ndarray:
    canvas = _crear_canvas()
    _texto(canvas, "Descartado.", 100, 280, COLOR_GRIS, 0.8, 2)
    _texto(canvas, "No se guardo ninguna clasificacion.",
           100, 320, COLOR_GRIS, 0.55)
    _texto(canvas, "Preparado para el siguiente libro...",
           100, 360, COLOR_GRIS, 0.48)
    return canvas


# ─────────────────────────────────────────────────────────────────────
# MODO CÁMARA PRINCIPAL
# ─────────────────────────────────────────────────────────────────────

def _callback_mouse(evento, mx, my, flags, datos):
    """Callback global del mouse — actualiza posición y clicks."""
    datos["mx"] = mx
    datos["my"] = my
    if evento == cv2.EVENT_LBUTTONDOWN:
        datos["click"] = (mx, my)


def _modo_camara():
    from motor.motor_inferencia import MotorInferencia
    motor = MotorInferencia()

    print("\nBiblioRAPIRO — Modo cámara")
    print("  ESPACIO o click en CAPTURAR para tomar foto")
    print("  Q → salir\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: no se pudo abrir la cámara")
        return

    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(VENTANA, ANCHO, ALTO)

    mouse = {"mx": 0, "my": 0, "click": None}
    cv2.setMouseCallback(VENTANA, _callback_mouse, mouse)

    # ── Definir botones fijos ─────────────────────────────────────────

    # Botón CAPTURAR — pantalla en vivo
    btn_capturar = Boton(ANCHO - 185, ALTO - 68, 175, 55,
                         "CAPTURAR  [ESPACIO]",
                         (0, 140, 0), (0, 180, 0))

    # Botones pantalla resultado
    fw_r = 415
    btn_confirmar = Boton(fw_r, ALTO - 95, 145, 42,
                          "CONFIRMAR",
                          (0, 130, 0), (0, 170, 0))
    btn_corregir  = Boton(fw_r + 155, ALTO - 95, 145, 42,
                          "CORREGIR",
                          (130, 100, 0), (170, 130, 0))
    btn_descartar = Boton(fw_r + 310, ALTO - 95, 145, 42,
                          "DESCARTAR",
                          (0, 0, 150), (0, 0, 200))
    botones_resultado = {
        "confirmar": btn_confirmar,
        "corregir":  btn_corregir,
        "descartar": btn_descartar,
    }

    # Botones de categoría — grilla 2 columnas x 5 filas
    COLS, FILAS = 2, 5
    CAT_W, CAT_H = 415, 52
    CAT_X0, CAT_Y0, GAP_X, GAP_Y = 10, 75, 8, 6
    botones_cat = []
    for i, cat in enumerate(CATEGORIAS):
        col  = i % COLS
        fila = i // COLS
        x    = CAT_X0 + col * (CAT_W + GAP_X)
        y    = CAT_Y0 + fila * (CAT_H + GAP_Y)
        tecla = str(i + 1) if i < 9 else "0"
        etiq  = f"[{tecla}] {cat[:30]}"
        botones_cat.append(Boton(x, y, CAT_W, CAT_H, etiq,
                                  COLOR_BOTON, COLOR_BOTON_HOVER))

    btn_cat_confirmar = Boton(10,  ALTO - 42, 200, 35,
                               "CONFIRMAR [ENTER]",
                               (0, 130, 0), (0, 170, 0))
    btn_cat_cancelar  = Boton(220, ALTO - 42, 200, 35,
                               "CANCELAR [ESC]",
                               (0, 0, 150), (0, 0, 200))

    # ── Estado de la UI ───────────────────────────────────────────────
    estado_ui       = "en_vivo"
    frame_capturado = None
    decision_actual = None
    tiempo_inicio   = None
    seleccion_cat   = None

    while True:
        key   = cv2.waitKey(1) & 0xFF
        click = mouse.pop("click", None) if "click" in mouse else None
        mx, my = mouse["mx"], mouse["my"]

        if key == ord('q'):
            break

        # ── EN VIVO ───────────────────────────────────────────────────
        if estado_ui == "en_vivo":
            ret, frame = cap.read()
            if not ret:
                break

            btn_capturar.actualizar_hover(mx, my)
            display = _pantalla_en_vivo(frame, btn_capturar)
            cv2.imshow(VENTANA, display)

            capturar = (key == ord(' ') or
                        (click and btn_capturar.fue_clickeado(*click)))

            if capturar:
                frame_capturado = frame.copy()
                estado_ui       = "procesando"
                print("\n📸 Capturando...")

        # ── PROCESANDO ────────────────────────────────────────────────
        elif estado_ui == "procesando":
            display = _pantalla_procesando(frame_capturado)
            cv2.imshow(VENTANA, display)
            cv2.waitKey(1)

            resultado       = procesar_imagen(frame_capturado)
            decision_actual = motor.procesar_sin_guardar(resultado)
            tiempo_inicio   = time.time()
            seleccion_cat   = None
            estado_ui       = "resultado"

            print(f"  → {decision_actual.categoria} "
                  f"({decision_actual.confianza:.1%}) [{decision_actual.fuente}]")

        # ── RESULTADO ─────────────────────────────────────────────────
        elif estado_ui == "resultado":
            tiempo_restante = max(0.0,
                TIMEOUT_CONFIRMACION - (time.time() - tiempo_inicio))

            for boton in botones_resultado.values():
                boton.actualizar_hover(mx, my)

            display = _pantalla_resultado(
                frame_capturado, decision_actual,
                tiempo_restante, botones_resultado
            )
            cv2.imshow(VENTANA, display)

            confirmar = (key == 13 or
                         (click and btn_confirmar.fue_clickeado(*click)))
            corregir  = (key == 8  or
                         (click and btn_corregir.fue_clickeado(*click)))
            descartar = (key == 27 or tiempo_restante <= 0 or
                         (click and btn_descartar.fue_clickeado(*click)))

            if confirmar:
                motor.confirmar_y_guardar(decision_actual)
                decision_actual._fue_correccion = False
                estado_ui     = "flash"
                tiempo_inicio = time.time()

            elif corregir:
                seleccion_cat = None
                tiempo_inicio = time.time()
                estado_ui     = "categorias"

            elif descartar:
                print("  Descartado.")
                estado_ui     = "descartado"
                tiempo_inicio = time.time()

        # ── CATEGORÍAS ────────────────────────────────────────────────
        elif estado_ui == "categorias":
            tiempo_restante = max(0.0,
                TIMEOUT_CONFIRMACION - (time.time() - tiempo_inicio))

            for boton in botones_cat:
                boton.actualizar_hover(mx, my)
            btn_cat_confirmar.actualizar_hover(mx, my)
            btn_cat_cancelar.actualizar_hover(mx, my)

            display = _pantalla_categorias(
                frame_capturado, seleccion_cat, tiempo_restante,
                botones_cat, btn_cat_confirmar, btn_cat_cancelar
            )
            cv2.imshow(VENTANA, display)

            # Selección por teclado
            if ord('1') <= key <= ord('9'):
                seleccion_cat = key - ord('1')
            elif key == ord('0'):
                seleccion_cat = 9

            # Selección por click en botón de categoría
            if click:
                for i, boton in enumerate(botones_cat):
                    if boton.fue_clickeado(*click):
                        seleccion_cat = i
                        break

            # Confirmar selección
            confirmar_cat = (key == 13 or
                             (click and btn_cat_confirmar.fue_clickeado(*click)))
            cancelar_cat  = (key == 27 or tiempo_restante <= 0 or
                             (click and btn_cat_cancelar.fue_clickeado(*click)))

            if confirmar_cat:
                if seleccion_cat is not None:
                    cat_correcta = CATEGORIAS[seleccion_cat]
                    motor.corregir_y_guardar(decision_actual, cat_correcta)
                    decision_actual.categoria       = cat_correcta
                    decision_actual._fue_correccion = True
                    estado_ui     = "flash"
                    tiempo_inicio = time.time()
                else:
                    print("  Primero seleccioná una categoría")

            elif cancelar_cat:
                print("  Cancelado.")
                estado_ui     = "descartado"
                tiempo_inicio = time.time()

        # ── FLASH ─────────────────────────────────────────────────────
        elif estado_ui == "flash":
            display = _pantalla_flash(
                decision_actual.categoria or "",
                getattr(decision_actual, "_fue_correccion", False)
            )
            cv2.imshow(VENTANA, display)
            if time.time() - tiempo_inicio >= 2.5:
                estado_ui = "en_vivo"

        # ── DESCARTADO ────────────────────────────────────────────────
        elif estado_ui == "descartado":
            cv2.imshow(VENTANA, _pantalla_descartado())
            if time.time() - tiempo_inicio >= 1.5:
                estado_ui = "en_vivo"

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────
# MODO IMAGEN STANDALONE
# ─────────────────────────────────────────────────────────────────────

def _modo_imagen(img_path: Path):
    from motor.motor_inferencia import MotorInferencia
    motor = MotorInferencia()

    imagen = cv2.imread(str(img_path))
    if imagen is None:
        print(f"Error: no se pudo leer {img_path}")
        return

    print(f"\nProcesando: {img_path.name}")
    resultado   = procesar_imagen(imagen)
    decision    = motor.procesar_sin_guardar(resultado)

    print(f"\n{'═'*55}")
    print(f"  Categoría  : {decision.categoria}")
    print(f"  Confianza  : {decision.confianza:.1%}")
    print(f"  Acción     : {decision.accion}")
    print(f"  Fuente     : {decision.fuente}")
    print(f"  Razón      : {decision.razon}")
    print(f"{'─'*55}")
    print("  ENTER=confirmar  |  c=corregir  |  esc=descartar")
    print(f"{'═'*55}\n")

    while True:
        key = input("Acción: ").strip().lower()
        if key == "":
            motor.confirmar_y_guardar(decision)
            print(f"  ✅ Guardado: {decision.categoria}")
            break
        elif key == "c":
            print("\n  Categorías:")
            for i, cat in enumerate(CATEGORIAS, 1):
                print(f"    [{i if i < 10 else 0}] {cat}")
            idx = input("  Número: ").strip()
            try:
                n = int(idx)
                cat_correcta = CATEGORIAS[n - 1] if n > 0 else CATEGORIAS[9]
                motor.corregir_y_guardar(decision, cat_correcta)
                print(f"  ✅ Corregido a: {cat_correcta}")
            except (ValueError, IndexError):
                print("  Número inválido")
            break
        elif key == "esc":
            print("  Descartado.")
            break


# ─────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, sys

    parser = argparse.ArgumentParser(description="Pipeline BiblioRAPIRO v2")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--imagen", help="Ruta a imagen de prueba")
    group.add_argument("--camara", action="store_true",
                       help="Modo cámara con botón de captura")
    args = parser.parse_args()

    if args.camara:
        _modo_camara()
    else:
        _modo_imagen(Path(args.imagen))