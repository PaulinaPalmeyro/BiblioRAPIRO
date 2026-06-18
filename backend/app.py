"""
BiblioRAPIRO — backend/app.py (versión 2)
==========================================
Agrega streaming MJPEG al backend existente.
Reemplaza backend/app.py anterior.
"""

import os
from flask import Flask
from flask_socketio import SocketIO
from flask_cors import CORS
from prometheus_flask_exporter import PrometheusMetrics


def crear_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"]   = os.environ.get("SECRET_KEY", "biblirapiro-dev-key")
    app.config["DEBUG"]        = os.environ.get("DEBUG", "false").lower() == "true"
    app.config["DATABASE_URL"] = os.environ.get("DATABASE_URL", None)

    CORS(app, resources={r"/*": {"origins": "*"}})

    # Expone /metrics para Prometheus
    PrometheusMetrics(app, group_by="endpoint", default_labels={"app": "biblirapiro"})

    socketio = SocketIO(
        app,
        cors_allowed_origins="*",
        async_mode="threading",
        logger=False,
        engineio_logger=False,
        ping_timeout=60,
        ping_interval=25,
    )

    # Rutas REST originales
    from rutas import registrar_rutas
    registrar_rutas(app, socketio)

    # Rutas de streaming (nuevas)
    from streaming import registrar_streaming
    registrar_streaming(app, socketio)

    # Eventos WebSocket
    from websocket import registrar_eventos
    registrar_eventos(socketio)

    return app, socketio


def crear_app_gunicorn():
    """Entry point para Gunicorn: gunicorn 'app:crear_app_gunicorn()'"""
    app, _ = crear_app()
    return app


if __name__ == "__main__":
    app, socketio = crear_app()
    puerto = int(os.environ.get("PORT", 5000))
    debug  = os.environ.get("DEBUG", "false").lower() == "true"

    print(f"\n{'='*55}")
    print(f"  BiblioRAPIRO - Backend v2")
    print(f"{'='*55}")
    db = os.environ.get("DATABASE_URL", "SQLite local (biblirapiro.db)")
    print(f"  Base de datos : {db[:55]}")
    print(f"  Puerto        : {puerto}")
    print(f"  Stream MJPEG  : http://localhost:{puerto}/stream")
    print(f"  iPad          : abrir ipad.html en Safari")
    print(f"{'='*55}\n")

    socketio.run(app, host="0.0.0.0", port=puerto, debug=debug,
                 allow_unsafe_werkzeug=True)