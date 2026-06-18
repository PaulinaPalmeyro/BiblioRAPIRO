"""
BiblioRAPIRO — backend/rutas.py
================================
Endpoints REST del backend.

POST /clasificar  → recibe imagen de la Pi, corre pipeline, emite resultado por WS
POST /confirmar   → recibe confirmación del iPad
POST /corregir    → recibe corrección del iPad
GET  /metricas    → métricas para monitoreo y dashboard
GET  /eventos     → últimos N eventos
GET  /catalogo    → contenido del catálogo
GET  /health      → healthcheck para Prometheus y load balancer
"""

import sys
import time
import base64
import threading
import numpy as np
import cv2
from pathlib import Path
from flask import Blueprint, request, jsonify, current_app
from prometheus_client import Counter, Histogram

# ── Métricas Prometheus ───────────────────────────────────────────────
_met_clasificaciones = Counter(
    "biblirapiro_clasificaciones_total",
    "Total de clasificaciones por accion",
    ["accion"],
)
_met_confianza = Histogram(
    "biblirapiro_confianza",
    "Distribución de confianza por accion",
    ["accion"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
)
_met_duracion = Histogram(
    "biblirapiro_pipeline_duracion_segundos",
    "Duración del pipeline de clasificación en segundos",
    buckets=[1, 2, 5, 10, 15, 20, 30, 45, 60],
)

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Estado compartido de la sesión actual
# En un solo iPad no hay problema de concurrencia
_sesion = {
    "decision":         None,   # última Decision del motor
    "frame_b64":        None,   # foto capturada en base64 para el iPad
    "texto_procesado":  None,
}


def registrar_rutas(app, socketio):
    """Registra todos los endpoints en la app Flask."""

    # ── POST /clasificar ─────────────────────────────────────────────
    @app.route("/clasificar", methods=["POST"])
    def clasificar():
        """
        Recibe una imagen de la Pi y corre el pipeline completo.

        Body: multipart/form-data con campo 'imagen' (archivo jpg/png)
              o JSON con campo 'imagen_b64' (base64)

        Respuesta inmediata a la Pi: { "estado": "procesando" }
        Resultado al iPad: WebSocket emit("resultado", {...})
        """
        # Leer imagen
        imagen_np = None

        if "imagen" in request.files:
            archivo = request.files["imagen"]
            datos   = np.frombuffer(archivo.read(), np.uint8)
            imagen_np = cv2.imdecode(datos, cv2.IMREAD_COLOR)
        elif request.is_json and "imagen_b64" in request.json:
            b64   = request.json["imagen_b64"]
            datos = np.frombuffer(base64.b64decode(b64), np.uint8)
            imagen_np = cv2.imdecode(datos, cv2.IMREAD_COLOR)

        if imagen_np is None:
            return jsonify({"error": "No se recibió imagen válida"}), 400

        # Nueva captura: limpiar sesión anterior para que /resultado_pendiente
        # no devuelva el resultado viejo mientras se procesa esta imagen
        _sesion["decision"]        = None
        _sesion["frame_b64"]       = None
        _sesion["texto_procesado"] = None

        # Guardar frame en base64 para enviarlo al iPad
        _, buffer = cv2.imencode(".jpg", imagen_np, [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_b64 = base64.b64encode(buffer).decode("utf-8")

        # Enviar el frame al iPad para mostrarlo en la pantalla de procesando
        socketio.emit("frame_capturado", {"imagen_b64": frame_b64})

        # Responder a la Pi inmediatamente
        # (el resultado llegará al iPad por WebSocket)
        socketio.emit("estado", {"estado": "procesando"})

        # Thread nativo del OS para que el GIL no bloquee el servidor durante la IA
        threading.Thread(
            target=_procesar_y_emitir,
            args=(imagen_np, frame_b64, socketio),
            daemon=True,
        ).start()

        return jsonify({"estado": "procesando"}), 202

    # ── POST /confirmar ──────────────────────────────────────────────
    @app.route("/confirmar", methods=["POST"])
    def confirmar():
        """
        El iPad confirma que la clasificación es correcta.
        Body JSON: { "evento_id": 5 }
        """
        if _sesion["decision"] is None:
            return jsonify({"error": "No hay clasificación pendiente"}), 400

        data      = request.get_json(force=True)
        evento_id = data.get("evento_id")

        from motor.motor_inferencia import MotorInferencia
        motor = MotorInferencia()
        motor.confirmar_y_guardar(_sesion["decision"])

        socketio.emit("confirmado", {
            "categoria": _sesion["decision"].categoria,
            "fue_correccion": False,
        })

        _sesion["decision"] = None
        return jsonify({"ok": True}), 200

    # ── POST /corregir ───────────────────────────────────────────────
    @app.route("/corregir", methods=["POST"])
    def corregir():
        """
        El iPad indica la categoría correcta.
        Body JSON: { "evento_id": 5, "categoria_correcta": "Derecho" }
        """
        if _sesion["decision"] is None:
            return jsonify({"error": "No hay clasificación pendiente"}), 400

        data               = request.get_json(force=True)
        categoria_correcta = data.get("categoria_correcta")

        if not categoria_correcta:
            return jsonify({"error": "Falta categoria_correcta"}), 400

        from motor.motor_inferencia import MotorInferencia
        motor = MotorInferencia()
        motor.corregir_y_guardar(_sesion["decision"], categoria_correcta)

        socketio.emit("confirmado", {
            "categoria":      categoria_correcta,
            "fue_correccion": True,
        })

        _sesion["decision"] = None
        return jsonify({"ok": True}), 200

    # ── POST /descartar ──────────────────────────────────────────────
    @app.route("/descartar", methods=["POST"])
    def descartar_resultado():
        """El iPad descartó o el timer expiró: limpiar sesión para próxima captura."""
        _sesion["decision"]        = None
        _sesion["frame_b64"]       = None
        _sesion["texto_procesado"] = None
        return jsonify({"ok": True}), 200

    # ── GET /resultado_pendiente ─────────────────────────────────────
    # Fallback HTTP para el iPad si el WebSocket no entregó el resultado
    @app.route("/resultado_pendiente", methods=["GET"])
    def resultado_pendiente():
        """
        El iPad puede hacer polling a este endpoint mientras está en la
        pantalla de procesando. Si el pipeline ya terminó pero el WebSocket
        no entregó el resultado, lo devuelve aquí.
        """
        if _sesion["decision"] is None:
            return jsonify({"listo": False}), 200

        decision = _sesion["decision"]
        return jsonify({
            "listo":         True,
            "categoria":     decision.categoria,
            "confianza":     decision.confianza,
            "estado":        decision.accion,
            "accion":        decision.accion,
            "mensaje":       decision.mensaje,
            "fuente":        decision.fuente,
            "razon":         decision.razon,
            "evento_id":     decision.evento_id,
            "top3":          decision.top3 if hasattr(decision, "top3") else [],
            "imagen_b64":    _sesion["frame_b64"],
            "requiere_conf": decision.requiere_confirmacion,
        }), 200

    # ── GET /metricas ────────────────────────────────────────────────
    @app.route("/metricas", methods=["GET"])
    def metricas():
        """
        Métricas del sistema para monitoreo y dashboard iPad.
        Prometheus también puede scrapear este endpoint.
        """
        import db as database
        data = database.obtener_metricas()
        return jsonify(data), 200

    # ── GET /eventos ─────────────────────────────────────────────────
    @app.route("/eventos", methods=["GET"])
    def eventos():
        """Últimos N eventos (default 20)."""
        import db as database
        n    = request.args.get("n", 20, type=int)
        data = database.obtener_eventos_recientes(n)
        # Serializar timestamps
        for e in data:
            if hasattr(e.get("timestamp"), "isoformat"):
                e["timestamp"] = e["timestamp"].isoformat()
        return jsonify(data), 200

    # ── GET /health ───────────────────────────────────────────────────
    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"}), 200
    
        # ── GET /ipad ─────────────────────────────────────────────────────
    # Sirve la interfaz web del iPad directamente desde el backend
    # El iPad solo necesita abrir http://<IP>:5000/ipad en Safari
    @app.route("/ipad")
    def ipad():
        from flask import send_file
        import os
        # Buscar ipad.html en la raíz del proyecto
        ruta = os.path.join(ROOT, "ipad.html")
        if not os.path.exists(ruta):
            return "ipad.html no encontrado. Copiá ipad.html a la raíz del proyecto.", 404
        return send_file(ruta)


# ─────────────────────────────────────────────────────────────────────
# FUNCIÓN DE PROCESAMIENTO EN BACKGROUND
# ─────────────────────────────────────────────────────────────────────

def _procesar_y_emitir(imagen_np: np.ndarray,
                        frame_b64: str,
                        socketio):
    """
    Corre el pipeline completo y emite el resultado por WebSocket.
    Se ejecuta en un hilo background para no bloquear el servidor.
    """
    sys.path.insert(0, str(ROOT))

    try:
        from pipeline import procesar_imagen
        from motor.motor_inferencia import MotorInferencia

        motor   = MotorInferencia()
        t_start = time.time()
        resultado = procesar_imagen(imagen_np)
        decision  = motor.procesar_sin_guardar(resultado)
        duracion  = time.time() - t_start

        # Registrar métricas
        _met_clasificaciones.labels(accion=decision.accion).inc()
        _met_confianza.labels(accion=decision.accion).observe(decision.confianza)
        _met_duracion.observe(duracion)

        # Guardar en sesión para que /confirmar y /corregir lo usen
        _sesion["decision"]        = decision
        _sesion["frame_b64"]       = frame_b64
        _sesion["texto_procesado"] = resultado.get("texto_procesado", "")

        # Emitir resultado al iPad por WebSocket
        socketio.emit("resultado", {
            "categoria":       decision.categoria,
            "confianza":       decision.confianza,
            "estado":          decision.accion,
            "accion":          decision.accion,
            "mensaje":         decision.mensaje,
            "fuente":          decision.fuente,
            "razon":           decision.razon,
            "evento_id":       decision.evento_id,
            "top3":            decision.top3 if hasattr(decision, "top3") else [],
            "imagen_b64":      frame_b64,
            "requiere_conf":   decision.requiere_confirmacion,
        })

    except Exception as e:
        socketio.emit("error_pipeline", {
            "mensaje": f"Error en el pipeline: {str(e)}",
            "detalle": str(e),
        })

