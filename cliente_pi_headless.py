"""
BiblioRAPIRO — cliente streaming headless para Raspberry Pi
============================================================
Lee frames directamente de /dev/video0 via V4L2 (OpenCV).
Controla los LEDs RGB de los ojos del Rapiro via serial (#PR command).

Protocolo serial Rapiro:
  Puerto : /dev/ttyAMA0  (o RAPIRO_SERIAL env var)
  Baud   : 57600  8N1
  Formato: #PRrrrGgggBbbbTttt\r
             ^^^       = rojo 000-255
                 ^^^   = verde 000-255
                     ^^^= azul 000-255
                         ^^^= tiempo en decimas de segundo

Fallback: si no hay serial disponible, usa la API HTTP del compañero
  (POST http://localhost:8080/command)

Uso:
    ~/.venv/bin/python cliente_pi_headless.py --url http://54.233.200.200:5000
"""

import os
import sys
import cv2
import time
import threading
import argparse
import numpy as np
import requests

# ── Configuracion ──────────────────────────────────────────────────────
BACKEND_URL  = os.environ.get("BACKEND_URL", "http://54.233.200.200:5000")
CAMERA_DEV   = int(os.environ.get("CAMERA_DEV", 0))
FPS_STREAM   = 10
RAPIRO_PORT  = os.environ.get("RAPIRO_SERIAL", "/dev/ttyAMA0")
RAPIRO_API   = os.environ.get("RAPIRO_API",    "http://localhost:8080")


# ─────────────────────────────────────────────────────────────────────
# CAMARA V4L2
# ─────────────────────────────────────────────────────────────────────

class Camara:
    def __init__(self, device: int = 0):
        self.device = device
        self._cap   = None
        self._lock  = threading.Lock()
        self._abrir()

    def _abrir(self):
        if self._cap:
            self._cap.release()
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, FPS_STREAM)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap

    def leer(self) -> "np.ndarray | None":
        with self._lock:
            if not self._cap or not self._cap.isOpened():
                self._abrir()
            ok, frame = self._cap.read()
            if not ok:
                self._abrir()
                return None
            return frame

    def info(self) -> str:
        if not self._cap or not self._cap.isOpened():
            return "sin camara"
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return f"{w}x{h}"

    def liberar(self):
        with self._lock:
            if self._cap:
                self._cap.release()


# ─────────────────────────────────────────────────────────────────────
# CONTROLADOR DE LEDs — OJOS DEL RAPIRO VIA SERIAL
# ─────────────────────────────────────────────────────────────────────

class LedController:
    """
    Controla los LEDs RGB de los ojos del Rapiro.

    Estrategia de acceso (en orden):
      1. Serial directo a /dev/ttyAMA0  (más confiable)
      2. API HTTP del compañero en localhost:8080
      3. Consola (mock) si ninguno está disponible
    """

    COLORES = {
        "azul":     (0,   0,   255),
        "verde":    (0,   255, 0  ),
        "amarillo": (255, 165, 0  ),
        "rojo":     (255, 0,   0  ),
        "apagado":  (0,   0,   0  ),
    }

    def __init__(self):
        self._serial    = None
        self._usar_api  = False
        self._color_act = None
        self._lock      = threading.Lock()
        self._blink_evt = threading.Event()

        # Intentar serial directo
        try:
            import serial as pyserial
            s = pyserial.Serial(RAPIRO_PORT, 57600, timeout=1)
            self._serial = s
            print(f"  Serial Rapiro: {RAPIRO_PORT} a 57600 baud")
        except Exception as e_serial:
            # Intentar API HTTP
            try:
                r = requests.get(f"{RAPIRO_API}/status", timeout=2)
                if r.status_code == 200:
                    self._usar_api = True
                    print(f"  Rapiro via API HTTP: {RAPIRO_API}")
            except Exception:
                print(f"  WARN: sin serial ({e_serial}) ni API HTTP — LEDs en consola")

    def _cmd_pr(self, r: int, g: int, b: int, t: int = 5) -> str:
        """Genera el comando #PR del Rapiro."""
        return f"#PR{r:03d}G{g:03d}B{b:03d}T{t:03d}\r"

    def _enviar(self, r: int, g: int, b: int, t: int = 5):
        """Envía el comando de color por serial o HTTP."""
        cmd = self._cmd_pr(r, g, b, t)
        if self._serial:
            try:
                self._serial.write(cmd.encode("ascii"))
                return
            except Exception as e:
                print(f"  WARN serial: {e}")
        if self._usar_api:
            try:
                requests.post(
                    f"{RAPIRO_API}/command",
                    json={"command": cmd.strip(), "wait": 0},
                    timeout=2,
                )
                return
            except Exception as e:
                print(f"  WARN API: {e}")

    def _aplicar(self, color: str, t: int = 5):
        rgb = self.COLORES.get(color, (0, 0, 0))
        self._enviar(*rgb, t=t)
        etiquetas = {
            "azul":     "AZUL     — STANDBY",
            "verde":    "VERDE    — CLASIFICADO",
            "amarillo": "AMARILLO — PROCESANDO",
            "rojo":     "ROJO     — NO RECONOCIDO",
            "apagado":  "APAGADO",
        }
        print(f"  LED: {etiquetas.get(color, color.upper())}")

    def set(self, color: str, duracion: float = 0):
        """Enciende el color. Si duracion > 0 vuelve a azul automáticamente."""
        with self._lock:
            self._blink_evt.set()
            self._color_act = color
            self._aplicar(color)

        if duracion > 0:
            def _reset():
                time.sleep(duracion)
                with self._lock:
                    if self._color_act == color:
                        self._color_act = "azul"
                        self._aplicar("azul")
            threading.Thread(target=_reset, daemon=True).start()

    def blink(self, color: str, intervalo: float = 0.4):
        """Parpadea el color hasta que se llame a set()."""
        self._blink_evt.clear()
        rgb = self.COLORES.get(color, (255, 165, 0))

        def _blink():
            encendido = True
            while not self._blink_evt.is_set():
                if encendido:
                    self._enviar(*rgb, t=2)
                else:
                    self._enviar(0, 0, 0, t=2)
                encendido = not encendido
                time.sleep(intervalo)

        threading.Thread(target=_blink, daemon=True).start()

    def apagar(self):
        with self._lock:
            self._blink_evt.set()
            self._enviar(0, 0, 0, t=2)

    def cleanup(self):
        self.apagar()
        if self._serial:
            try:
                self._serial.close()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────
# LOGICA DE CLASIFICACION Y LEDs
# ─────────────────────────────────────────────────────────────────────

def _accion_a_led(accion: str) -> str:
    return {
        "luz_verde":    "verde",
        "luz_amarilla": "amarillo",
        "luz_roja":     "rojo",
    }.get(accion, "rojo")


def _clasificar_y_actualizar_led(frame: np.ndarray, led: LedController) -> None:
    led.blink("amarillo", intervalo=0.4)

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    try:
        r = requests.post(
            f"{BACKEND_URL}/clasificar",
            files={"imagen": ("foto.jpg", buf.tobytes(), "image/jpeg")},
            timeout=30,
        )
        print(f"  [CAPTURA] /clasificar -> {r.status_code} {r.json()}")
    except Exception as exc:
        print(f"  [CAPTURA] ERROR -> {exc}")
        led.set("rojo", duracion=4)
        return

    print("  [LED] Esperando resultado del pipeline...")
    for _ in range(60):
        time.sleep(1.5)
        try:
            resp = requests.get(f"{BACKEND_URL}/resultado_pendiente", timeout=5)
            data = resp.json()
            if data.get("listo"):
                accion    = data.get("accion", "luz_roja")
                confianza = data.get("confianza", 0.0)
                color     = _accion_a_led(accion)
                print(f"  [LED] {accion} ({confianza:.0%}) -> {color}")
                led.set(color, duracion=8)
                return
        except Exception:
            pass

    print("  [LED] Timeout esperando resultado")
    led.set("rojo", duracion=4)


# ─────────────────────────────────────────────────────────────────────
# BUCLE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────

def run(backend_url: str, device: int, fps: int) -> None:
    global BACKEND_URL, CAMERA_DEV, FPS_STREAM
    BACKEND_URL = backend_url
    CAMERA_DEV  = device
    FPS_STREAM  = fps

    print("=" * 55)
    print("  BiblioRAPIRO — cliente Pi headless")
    print("=" * 55)
    print(f"  Backend    : {BACKEND_URL}")
    print(f"  Camara     : /dev/video{CAMERA_DEV}")
    print(f"  FPS feed   : {FPS_STREAM}")
    print("=" * 55)

    led = LedController()

    print("  Abriendo camara...", end=" ", flush=True)
    cam = Camara(CAMERA_DEV)
    frame_test = cam.leer()
    if frame_test is None:
        print("ERROR")
        print(f"  No se pudo leer de /dev/video{CAMERA_DEV}")
        led.cleanup()
        sys.exit(1)
    print(f"OK ({cam.info()})")

    led.set("azul")
    print("  Streaming iniciado. Ctrl+C para detener.\n")

    intervalo = 1.0 / FPS_STREAM
    errores   = 0

    try:
        while True:
            t0    = time.time()
            frame = cam.leer()

            if frame is None:
                errores += 1
                if errores % 10 == 1:
                    print(f"  WARN: sin frame de camara (intento {errores})")
                time.sleep(0.5)
                continue
            errores = 0

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            try:
                r    = requests.post(
                    f"{BACKEND_URL}/stream/frame",
                    files={"frame": ("frame.jpg", buf.tobytes(), "image/jpeg")},
                    timeout=3,
                )
                data = r.json()
                if data.get("capturar"):
                    print("  >>> Senal de captura — lanzando pipeline")
                    foto = cam.leer()
                    if foto is None:
                        foto = frame
                    threading.Thread(
                        target=_clasificar_y_actualizar_led,
                        args=(foto, led),
                        daemon=True,
                    ).start()
            except requests.exceptions.ConnectionError:
                print(f"  WARN: sin conexion a {BACKEND_URL}")
                time.sleep(2)
            except Exception as exc:
                print(f"  WARN: {exc}")

            elapsed  = time.time() - t0
            to_sleep = intervalo - elapsed
            if to_sleep > 0:
                time.sleep(to_sleep)

    except KeyboardInterrupt:
        print("\n  Detenido.")
    finally:
        led.set("azul")
        led.cleanup()
        cam.liberar()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BiblioRAPIRO — cliente Pi headless")
    parser.add_argument("--url",    default=BACKEND_URL,  help="URL del backend")
    parser.add_argument("--device", type=int, default=CAMERA_DEV, help="Numero de /dev/videoN")
    parser.add_argument("--fps",    type=int, default=FPS_STREAM,  help="FPS del stream")
    args = parser.parse_args()

    run(args.url, args.device, args.fps)
