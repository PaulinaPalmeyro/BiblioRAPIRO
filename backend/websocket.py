"""
BiblioRAPIRO — backend/websocket.py
=====================================
Eventos WebSocket (Flask-SocketIO).

Gestiona la conexión del iPad al backend.
Un solo cliente (iPad) a la vez.
"""

from flask_socketio import SocketIO, emit


def registrar_eventos(socketio: SocketIO):

    @socketio.on("connect")
    def on_connect():
        print("  📱 iPad conectado")
        emit("bienvenida", {
            "mensaje": "BiblioRAPIRO conectado",
            "version": "1.0",
        })

    @socketio.on("disconnect")
    def on_disconnect():
        print("  📱 iPad desconectado")

    @socketio.on("ping_cliente")
    def on_ping(data):
        """El iPad puede hacer ping para verificar conexión."""
        emit("pong_servidor", {"ok": True})