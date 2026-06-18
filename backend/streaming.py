"""
BiblioRAPIRO — backend/streaming.py
=====================================
Módulo de streaming MJPEG y trigger de captura.

Agrega al backend:
  GET  /stream          → MJPEG stream del feed de la Pi
  POST /stream/frame    → Pi envía un frame del feed en vivo
  POST /stream/capturar → iPad pide a la Pi que capture
  GET  /stream/estado   → estado actual del sistema
"""

import time
import threading
from flask import Response, jsonify, request
from prometheus_client import Counter

_met_frames = Counter(
    "biblirapiro_frames_total",
    "Total de frames recibidos de la Pi",
)

# ─────────────────────────────────────────────────────────────────────
# ESTADO GLOBAL DEL STREAM
# ─────────────────────────────────────────────────────────────────────

_estado_stream = {
    "ultimo_frame":   None,    # bytes JPEG del último frame recibido
    "t_ultimo_frame": 0,       # timestamp del último frame
    "capturar":       False,   # True cuando el iPad pidió capturar
    "estado":         "esperando",
    # Estados: esperando | streaming | capturando | procesando | resultado
}
_lock = threading.Lock()


def registrar_streaming(app, socketio):
    """Registra los endpoints de streaming en la app Flask."""

    # ── POST /stream/frame ────────────────────────────────────────────
    # La Pi envía un frame JPEG cada ~100ms (10fps)
    @app.route("/stream/frame", methods=["POST"])
    def recibir_frame():
        if "frame" not in request.files:
            return jsonify({"error": "sin frame"}), 400

        frame_bytes = request.files["frame"].read()
        _met_frames.inc()

        with _lock:
            _estado_stream["ultimo_frame"]   = frame_bytes
            _estado_stream["t_ultimo_frame"] = time.time()
            if _estado_stream["estado"] == "esperando":
                _estado_stream["estado"] = "streaming"

        # Devolver si hay que capturar
        capturar = _estado_stream["capturar"]
        if capturar:
            with _lock:
                _estado_stream["capturar"] = False
                _estado_stream["estado"]   = "capturando"

        return jsonify({"capturar": capturar}), 200

    # ── GET /stream ───────────────────────────────────────────────────
    # MJPEG stream — el iPad abre esto como src de un <img>
    @app.route("/stream")
    def mjpeg_stream():
        def generar():
            ultimo_enviado = 0
            while True:
                with _lock:
                    frame  = _estado_stream["ultimo_frame"]
                    t_frame = _estado_stream["t_ultimo_frame"]

                if frame and t_frame > ultimo_enviado:
                    ultimo_enviado = t_frame
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" +
                        frame +
                        b"\r\n"
                    )
                elif frame:
                    # Reenvía el último frame para mantener la conexión viva
                    # mientras la Pi no envía (ej: durante el pipeline de IA)
                    time.sleep(0.1)
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" +
                        frame +
                        b"\r\n"
                    )
                else:
                    time.sleep(0.05)

        return Response(
            generar(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control":               "no-cache",
                "X-Accel-Buffering":           "no",
                "Access-Control-Allow-Origin": "*",
            }
        )

    # ── POST /stream/capturar ─────────────────────────────────────────
    # El iPad presiona CAPTURAR → backend le dice a la Pi que capture
    @app.route("/stream/capturar", methods=["POST"])
    def pedir_captura():
        with _lock:
            _estado_stream["capturar"] = True
            _estado_stream["estado"]   = "capturando"

        # Notificar al iPad que la captura fue solicitada
        socketio.emit("estado_sistema", {"estado": "capturando"})

        return jsonify({"ok": True}), 200

    # ── GET /stream/ultimo ────────────────────────────────────────────
    # Sirve el último frame como JPEG estático (para polling desde ipad.html)
    @app.route("/stream/ultimo")
    def stream_ultimo():
        import cv2
        import numpy as np
        with _lock:
            frame = _estado_stream["ultimo_frame"]

        if frame is None:
            img = np.zeros((360, 640, 3), dtype=np.uint8)
            _, buf = cv2.imencode(".jpg", img)
            frame = buf.tobytes()

        return Response(
            frame,
            mimetype="image/jpeg",
            headers={
                "Cache-Control":               "no-cache, no-store, must-revalidate",
                "Pragma":                      "no-cache",
                "Expires":                     "0",
                "Access-Control-Allow-Origin": "*",
            },
        )

    # ── GET /stream/estado ────────────────────────────────────────────
    @app.route("/stream/estado")
    def estado_stream():
        with _lock:
            segundos_sin_frame = time.time() - _estado_stream["t_ultimo_frame"]
            pi_conectada = segundos_sin_frame < 10.0

        return jsonify({
            "estado":       _estado_stream["estado"],
            "pi_conectada": pi_conectada,
            "segundos_sin_frame": round(segundos_sin_frame, 1),
        }), 200