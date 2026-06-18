"""
BiblioRAPIRO — cliente_pi.py (versión 2)
=========================================
Agrega streaming MJPEG al cliente Pi.

Cambios respecto a v1:
  - Hilo de streaming: envía frames continuamente al backend
  - El backend responde si debe capturar (trigger desde iPad)
  - Al recibir señal de captura: toma foto y la envía al pipeline
  - Sigue funcionando ESPACIO y botón táctil como trigger local
"""

import os
import sys
import cv2
import time
import threading
import argparse
import numpy as np
import requests

DEFAULT_BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:5000")
CAMARA_INDEX        = int(os.environ.get("CAMARA_INDEX", 0))
JPEG_STREAM         = 60   # calidad JPEG para el stream (menor = más rápido)
JPEG_CAPTURA        = 90   # calidad JPEG para la foto de clasificación
FPS_STREAM          = 15   # frames por segundo del stream
ANCHO, ALTO         = 960, 540
VENTANA             = "BiblioRAPIRO - Pi"

LED_PIN_R = int(os.environ.get("LED_PIN_R", 17))
LED_PIN_G = int(os.environ.get("LED_PIN_G", 27))
LED_PIN_Y = int(os.environ.get("LED_PIN_Y", 22))
BTN_PIN   = int(os.environ.get("BTN_PIN",   18))

COLOR_VERDE    = (0, 220, 0)
COLOR_AMARILLO = (0, 200, 255)
COLOR_ROJO     = (0, 0, 220)
COLOR_BLANCO   = (255, 255, 255)
COLOR_NEGRO    = (0, 0, 0)
COLOR_GRIS     = (160, 160, 160)
COLOR_FONDO    = (30, 30, 30)
COLOR_BOTON    = (0, 140, 0)
COLOR_BOTON_H  = (0, 180, 0)


# ─────────────────────────────────────────────────────────────────────
# GPIO
# ─────────────────────────────────────────────────────────────────────

class GPIO:
    def __init__(self):
        self._en_pi = False
        try:
            import RPi.GPIO as gpio
            self._gpio = gpio
            self._gpio.setmode(gpio.BCM)
            self._gpio.setup(LED_PIN_R, gpio.OUT, initial=gpio.LOW)
            self._gpio.setup(LED_PIN_G, gpio.OUT, initial=gpio.LOW)
            self._gpio.setup(LED_PIN_Y, gpio.OUT, initial=gpio.LOW)
            self._gpio.setup(BTN_PIN, gpio.IN, pull_up_down=gpio.PUD_UP)
            self._en_pi = True
            print("  OK GPIO inicializado (Raspberry Pi)")
        except (ImportError, RuntimeError):
            print("  INFO GPIO no disponible - modo simulacion (PC)")

    def leer_boton(self):
        if not self._en_pi:
            return False
        return self._gpio.input(BTN_PIN) == self._gpio.LOW

    def led(self, estado):
        if self._en_pi:
            self._gpio.output(LED_PIN_R, estado == "rojo")
            self._gpio.output(LED_PIN_G, estado == "verde")
            self._gpio.output(LED_PIN_Y, estado == "amarillo")
        else:
            nombres = {"verde": "VERDE", "amarillo": "AMARILLO",
                       "rojo": "ROJO", "apagado": "APAGADO"}
            print(f"  LED: {nombres.get(estado, estado)}")

    def limpiar(self):
        if self._en_pi:
            self._gpio.cleanup()


# ─────────────────────────────────────────────────────────────────────
# BOTÓN TÁCTIL
# ─────────────────────────────────────────────────────────────────────

class Boton:
    def __init__(self, x, y, w, h, texto, color, color_hover):
        self.x = x; self.y = y
        self.w = w; self.h = h
        self.texto = texto
        self.color = color
        self.color_hover = color_hover
        self._hover = False

    def actualizar(self, mx, my):
        self._hover = (self.x <= mx <= self.x + self.w and
                       self.y <= my <= self.y + self.h)

    def clickeado(self, mx, my):
        return (self.x <= mx <= self.x + self.w and
                self.y <= my <= self.y + self.h)

    def dibujar(self, img):
        c = self.color_hover if self._hover else self.color
        cv2.rectangle(img, (self.x, self.y),
                      (self.x + self.w, self.y + self.h), c, -1)
        cv2.rectangle(img, (self.x, self.y),
                      (self.x + self.w, self.y + self.h), COLOR_BLANCO, 2)
        (tw, th), _ = cv2.getTextSize(
            self.texto, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        tx = self.x + (self.w - tw) // 2
        ty = self.y + (self.h + th) // 2
        cv2.putText(img, self.texto, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    COLOR_BLANCO, 2, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────
# PANTALLAS
# ─────────────────────────────────────────────────────────────────────

def _t(img, texto, x, y, color=COLOR_BLANCO, escala=0.55, grosor=1):
    cv2.putText(img, str(texto), (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def pantalla_feed(frame, boton, estado, backend_url):
    display = cv2.resize(frame.copy(), (ANCHO, ALTO))
    overlay = display.copy()
    cv2.rectangle(overlay, (0, ALTO - 85), (ANCHO, ALTO), COLOR_NEGRO, -1)
    cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)

    _t(display, "BiblioRAPIRO", 12, 30, COLOR_BLANCO, 0.75, 2)
    _t(display, f"Streaming a: {backend_url}", 12, 50, COLOR_GRIS, 0.38)

    color_est = {"streaming": COLOR_VERDE,
                 "capturando": COLOR_AMARILLO,
                 "error": COLOR_ROJO}.get(estado, COLOR_GRIS)
    msg = {"streaming": "En vivo - presiona CAPTURAR cuando el libro este listo",
           "capturando": "Capturando...",
           "procesando": "Procesando en el servidor...",
           "resultado": "Resultado enviado al iPad",
           "error": "Error de conexion"}.get(estado, estado)

    _t(display, msg, 12, ALTO - 55, color_est, 0.55, 2)
    _t(display, "ESPACIO = Capturar   Q = Salir", 12, ALTO - 28, COLOR_GRIS, 0.4)
    boton.dibujar(display)
    return display


def pantalla_procesando(frame_cap, t_inicio):
    canvas = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
    canvas[:] = COLOR_FONDO

    h, w = frame_cap.shape[:2]
    escala = min((ANCHO // 2 - 20) / w, (ALTO - 40) / h)
    nw, nh = int(w * escala), int(h * escala)
    foto = cv2.resize(frame_cap, (nw, nh))
    xo = max(0, (ANCHO // 2 - nw) // 2)
    yo = max(0, (ALTO - nh) // 2)
    canvas[yo:yo + nh, xo:xo + nw] = foto

    px = ANCHO // 2 + 20
    _t(canvas, "Procesando en cloud...", px, 80, COLOR_AMARILLO, 0.7, 2)

    pasos = ["Detectando libro...", "Leyendo texto...",
             "Clasificando...", "Generando resultado..."]
    elapsed = time.time() - t_inicio
    paso_actual = min(int(elapsed / 1.8), len(pasos) - 1)

    for i, paso in enumerate(pasos):
        if i < paso_actual:
            c, pre = COLOR_VERDE, "OK "
        elif i == paso_actual:
            c, pre = COLOR_AMARILLO, ">> "
        else:
            c, pre = COLOR_GRIS, "   "
        _t(canvas, pre + paso, px, 140 + i * 42, c, 0.5)

    _t(canvas, f"{elapsed:.1f}s", px, ALTO - 25, COLOR_GRIS, 0.45)
    return canvas


def pantalla_resultado(resultado):
    canvas = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
    canvas[:] = COLOR_FONDO

    accion    = resultado.get("accion", "")
    categoria = resultado.get("categoria") or "No identificado"
    confianza = resultado.get("confianza", 0)
    mensaje   = resultado.get("mensaje", "")

    color = {"luz_verde": COLOR_VERDE, "luz_amarilla": COLOR_AMARILLO,
             "luz_roja": COLOR_ROJO}.get(accion, COLOR_GRIS)
    etiqueta = {"luz_verde": "CLASIFICADO", "luz_amarilla": "REQUIERE REVISION",
                "luz_roja": "NO RECONOCIDO"}.get(accion, "RESULTADO")

    cv2.rectangle(canvas, (20, 20), (ANCHO - 20, ALTO - 20), color, 4)
    _t(canvas, "BiblioRAPIRO", 50, 75, COLOR_BLANCO, 0.8, 2)
    _t(canvas, etiqueta, 50, 125, color, 0.75, 2)

    palabras = categoria.split()
    mid = max(1, len(palabras) // 2)
    _t(canvas, " ".join(palabras[:mid]), 50, 195, COLOR_BLANCO, 0.75, 2)
    if len(palabras) > mid:
        _t(canvas, " ".join(palabras[mid:]), 50, 235, COLOR_BLANCO, 0.75, 2)

    _t(canvas, f"Confianza: {confianza:.1%}", 50, 295, color, 0.65, 2)
    _t(canvas, mensaje[:65], 50, 355, COLOR_GRIS, 0.48)
    _t(canvas, "Ver iPad para confirmar o corregir",
       50, ALTO - 55, COLOR_GRIS, 0.5)
    _t(canvas, "Volviendo en 3 segundos...", 50, ALTO - 28, COLOR_GRIS, 0.45)
    return canvas


# ─────────────────────────────────────────────────────────────────────
# HILO DE STREAMING
# ─────────────────────────────────────────────────────────────────────

def _hilo_streaming(cap_ref, backend_url, estado_ref, gpio):
    """
    Envía frames continuamente al backend a ~10fps.
    El backend responde {"capturar": true/false}.
    Si capturar=true, activa la captura de alta calidad.
    """
    intervalo = 1.0 / FPS_STREAM
    print(f"  Streaming iniciado a {FPS_STREAM}fps → {backend_url}/stream/frame")

    while estado_ref["corriendo"]:
        t_inicio = time.time()

        # Solo streamear cuando estamos en modo feed
        if estado_ref["estado"] not in ("streaming", "listo", "esperando"):
            time.sleep(intervalo)
            continue

        frame = cap_ref["ultimo_frame"]
        if frame is None:
            time.sleep(0.05)
            continue

        try:
            # Redimensionar para el stream (más liviano)
            frame_small = cv2.resize(frame, (640, 360))
            _, buffer = cv2.imencode(
                ".jpg", frame_small,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_STREAM]
            )

            r = requests.post(
                f"{backend_url}/stream/frame",
                files={"frame": ("frame.jpg", buffer.tobytes(), "image/jpeg")},
                timeout=2,
            )

            if r.status_code == 200:
                data = r.json()
                # El iPad presionó CAPTURAR
                if data.get("capturar"):
                    print("  Captura solicitada desde iPad")
                    estado_ref["capturar_ahora"] = True
                    gpio.led("amarillo")

                # Actualizar estado según lo que devuelve el backend
                if estado_ref["estado"] == "esperando":
                    estado_ref["estado"] = "streaming"

        except requests.exceptions.Timeout:
            pass
        except Exception as e:
            if estado_ref["corriendo"]:
                pass  # Errores transitorios son normales

        # Mantener el FPS objetivo
        elapsed = time.time() - t_inicio
        sleep_t = max(0, intervalo - elapsed)
        time.sleep(sleep_t)


# ─────────────────────────────────────────────────────────────────────
# HILOS DE ENVÍO Y POLLING
# ─────────────────────────────────────────────────────────────────────

def _hilo_enviar(imagen_np, backend_url, estado_ref):
    try:
        _, buffer = cv2.imencode(
            ".jpg", imagen_np, [cv2.IMWRITE_JPEG_QUALITY, JPEG_CAPTURA])
        r = requests.post(
            f"{backend_url}/clasificar",
            files={"imagen": ("frame.jpg", buffer.tobytes(), "image/jpeg")},
            timeout=60,
        )
        if r.status_code in (200, 202):
            estado_ref["estado"] = "procesando"
            print("  OK Imagen enviada al pipeline")
        else:
            estado_ref["estado"] = "error"
    except Exception as e:
        estado_ref["estado"] = "error"
        print(f"  ERROR {e}")


def _hilo_polling(backend_url, estado_ref, gpio):
    # Pollea /resultado_pendiente — no requiere que el evento esté en DB
    # (el backend guarda en DB solo cuando el usuario confirma en el iPad)
    for _ in range(45):
        time.sleep(2)
        if estado_ref["estado"] != "procesando":
            return
        try:
            r = requests.get(f"{backend_url}/resultado_pendiente", timeout=5)
            if r.status_code == 200:
                data = r.json()
                if data.get("listo"):
                    accion = data.get("accion", "")
                    estado_ref["resultado"] = {
                        "accion":    accion,
                        "categoria": data.get("categoria"),
                        "confianza": data.get("confianza", 0),
                        "mensaje":   data.get("mensaje", ""),
                    }
                    estado_ref["estado"] = "resultado"
                    if accion == "luz_verde":
                        gpio.led("verde")
                    elif accion == "luz_amarilla":
                        gpio.led("amarillo")
                    else:
                        gpio.led("rojo")
                    return
        except Exception:
            pass

    if estado_ref["estado"] == "procesando":
        estado_ref["estado"] = "error"
        gpio.led("rojo")


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

def main(backend_url):
    print(f"\n{'='*55}")
    print(f"  BiblioRAPIRO - Cliente Pi v2")
    print(f"{'='*55}")
    print(f"  Backend  : {backend_url}")
    print(f"  Stream   : {backend_url}/stream  (ver desde iPad)")

    try:
        r = requests.get(f"{backend_url}/health", timeout=5)
        print("  OK Backend disponible" if r.status_code == 200
              else "  WARN Backend con error")
    except Exception:
        print("  WARN Backend no disponible - continuando")

    gpio = GPIO()
    gpio.led("apagado")

    cap = cv2.VideoCapture(CAMARA_INDEX)
    if not cap.isOpened():
        print(f"  ERROR No se pudo abrir camara {CAMARA_INDEX}")
        gpio.limpiar()
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print(f"  OK Camara iniciada")
    print(f"{'='*55}\n")

    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(VENTANA, ANCHO, ALTO)

    mouse = {"mx": 0, "my": 0}
    clicks = []

    def _cb(ev, mx, my, flags, _):
        mouse["mx"] = mx
        mouse["my"] = my
        if ev == cv2.EVENT_LBUTTONDOWN:
            clicks.append((mx, my))

    cv2.setMouseCallback(VENTANA, _cb)

    btn = Boton(ANCHO - 210, ALTO - 75, 195, 60,
                "CAPTURAR", COLOR_BOTON, COLOR_BOTON_H)

    # Estado compartido entre hilos
    cap_ref = {"ultimo_frame": None}
    estado_ref = {
        "corriendo":      True,
        "estado":         "esperando",
        "capturar_ahora": False,
        "resultado":      None,
    }

    # Arrancar hilo de streaming
    hilo_stream = threading.Thread(
        target=_hilo_streaming,
        args=(cap_ref, backend_url, estado_ref, gpio),
        daemon=True,
    )
    hilo_stream.start()

    frame_capturado = None
    t_captura       = None
    t_resultado     = None
    polling_activo  = False

    while True:
        key   = cv2.waitKey(1) & 0xFF
        click = clicks.pop(0) if clicks else None
        mx, my = mouse["mx"], mouse["my"]

        if key == ord('q'):
            estado_ref["corriendo"] = False
            break

        # Leer frame de cámara
        ret, frame = cap.read()
        if ret:
            cap_ref["ultimo_frame"] = frame.copy()

        estado = estado_ref["estado"]

        # ── FEED EN VIVO ──────────────────────────────────────────────
        if estado in ("esperando", "streaming", "listo", "error"):
            if ret:
                btn.actualizar(mx, my)
                cv2.imshow(VENTANA, pantalla_feed(
                    frame, btn, estado, backend_url))

            # Trigger de captura: local (ESPACIO/botón) o remoto (iPad)
            capturar = (
                key == ord(' ') or
                gpio.leer_boton() or
                (click is not None and btn.clickeado(*click)) or
                estado_ref["capturar_ahora"]
            )

            if capturar:
                estado_ref["capturar_ahora"] = False
                ret2, frame2 = cap.read()
                frame_capturado = frame2.copy() if ret2 else (frame.copy() if ret else None)
                if frame_capturado is not None:
                    t_captura = time.time()
                    polling_activo = False
                    estado_ref["estado"]    = "enviando"
                    estado_ref["resultado"] = None
                    gpio.led("amarillo")
                    print("\nCapturando y enviando al pipeline...")
                    threading.Thread(
                        target=_hilo_enviar,
                        args=(frame_capturado, backend_url, estado_ref),
                        daemon=True,
                    ).start()

        # ── ENVIANDO / PROCESANDO ─────────────────────────────────────
        elif estado in ("enviando", "procesando", "capturando"):
            if frame_capturado is not None:
                cv2.imshow(VENTANA, pantalla_procesando(frame_capturado, t_captura))

            if estado == "procesando" and not polling_activo:
                polling_activo = True
                threading.Thread(
                    target=_hilo_polling,
                    args=(backend_url, estado_ref, gpio),
                    daemon=True,
                ).start()

        # ── RESULTADO ─────────────────────────────────────────────────
        elif estado == "resultado":
            if t_resultado is None:
                t_resultado    = time.time()
                polling_activo = False

            if estado_ref["resultado"]:
                cv2.imshow(VENTANA, pantalla_resultado(estado_ref["resultado"]))

            if time.time() - t_resultado >= 3.0:
                estado_ref["estado"] = "streaming"
                t_resultado          = None
                gpio.led("apagado")

    cap.release()
    cv2.destroyAllWindows()
    gpio.led("apagado")
    gpio.limpiar()
    print("\n  Cliente detenido.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cliente Raspberry Pi v2 - BiblioRAPIRO")
    parser.add_argument("--url", default=DEFAULT_BACKEND_URL,
                        help=f"URL del backend (default: {DEFAULT_BACKEND_URL})")
    args = parser.parse_args()
    main(args.url)