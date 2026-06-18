"""
BiblioRAPIRO — backend/db.py
==============================
Abstracción de base de datos.

Local (desarrollo): SQLite — reutiliza motor/base_datos.py
Cloud (producción): PostgreSQL en RDS

La lógica de negocio (rutas, websocket) llama siempre
a las mismas funciones sin saber qué motor usa abajo.

La variable DATABASE_URL define cuál se usa:
    No definida → SQLite
    postgresql://... → PostgreSQL
"""

import os
import sys
from pathlib import Path

# Agregar el directorio raíz al path para importar motor/
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

DATABASE_URL = os.environ.get("DATABASE_URL", None)

_pool = None


def _usar_postgres() -> bool:
    return DATABASE_URL is not None and DATABASE_URL.startswith("postgresql")


def _obtener_pool():
    global _pool
    if _pool is None and _usar_postgres():
        import psycopg2.pool
        _pool = psycopg2.pool.ThreadedConnectionPool(
            minconn=1, maxconn=10, dsn=DATABASE_URL
        )
    return _pool


# ─────────────────────────────────────────────────────────────────────
# INTERFAZ UNIFICADA
# ─────────────────────────────────────────────────────────────────────

def registrar_evento(texto_ocr: str,
                      texto_procesado: str,
                      categoria_predicha: str,
                      confianza: float,
                      estado: str,
                      accion_tomada: str,
                      clase_yolo: str = None,
                      confianza_yolo: float = None,
                      top3: list = None,
                      fuente: str = "pipeline") -> int:
    """Registra un evento de clasificación. Devuelve el ID."""
    if _usar_postgres():
        return _pg_registrar_evento(
            texto_ocr, texto_procesado, categoria_predicha,
            confianza, estado, accion_tomada,
            clase_yolo, confianza_yolo, top3, fuente
        )
    else:
        from motor.base_datos import BaseDatos
        db = BaseDatos()
        return db.registrar_evento(
            texto_ocr=texto_ocr,
            texto_procesado=texto_procesado,
            categoria_predicha=categoria_predicha,
            confianza=confianza,
            estado=estado,
            accion_tomada=accion_tomada,
            clase_yolo=clase_yolo,
            confianza_yolo=confianza_yolo,
            top3=top3,
            fuente=fuente,
        )


def registrar_correccion(evento_id: int, categoria_correcta: str):
    """Marca un evento como corregido."""
    if _usar_postgres():
        _pg_registrar_correccion(evento_id, categoria_correcta)
    else:
        from motor.base_datos import BaseDatos
        BaseDatos().registrar_correccion_en_evento(evento_id, categoria_correcta)


def buscar_en_catalogo(texto: str) -> dict | None:
    """Busca si el libro ya fue clasificado antes."""
    if _usar_postgres():
        return _pg_buscar_catalogo(texto)
    else:
        from motor.base_datos import BaseDatos
        return BaseDatos().buscar_en_catalogo(texto)


def guardar_en_catalogo(texto: str,
                         categoria_correcta: str,
                         fuente: str = "correccion_humana",
                         confianza: float = 1.0):
    """Guarda o actualiza una entrada en el catálogo."""
    if _usar_postgres():
        _pg_guardar_catalogo(texto, categoria_correcta, fuente, confianza)
    else:
        from motor.base_datos import BaseDatos
        BaseDatos().guardar_en_catalogo(texto, categoria_correcta, fuente, confianza)


def obtener_metricas() -> dict:
    """Devuelve métricas globales del sistema."""
    if _usar_postgres():
        return _pg_obtener_metricas()
    else:
        from motor.base_datos import BaseDatos
        return BaseDatos().obtener_metricas()


def obtener_eventos_recientes(n: int = 20) -> list:
    """Devuelve los N eventos más recientes."""
    if _usar_postgres():
        return _pg_eventos_recientes(n)
    else:
        from motor.base_datos import BaseDatos
        return BaseDatos().obtener_eventos_recientes(n)


# ─────────────────────────────────────────────────────────────────────
# IMPLEMENTACIÓN POSTGRESQL
# Se activa cuando DATABASE_URL está definida (entorno cloud)
# ─────────────────────────────────────────────────────────────────────

def _pg_conectar():
    pool = _obtener_pool()
    if pool:
        conn = pool.getconn()
        conn.autocommit = True
        return conn
    import psycopg2
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = True
    return conn


def _pg_cerrar(conn):
    pool = _obtener_pool()
    if pool:
        pool.putconn(conn)
    else:
        conn.close()


def _pg_inicializar():
    """Crea las tablas en PostgreSQL si no existen."""
    conn = _pg_conectar()
    cur  = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS eventos (
            id                  SERIAL PRIMARY KEY,
            timestamp           TIMESTAMPTZ DEFAULT NOW(),
            texto_ocr           TEXT,
            texto_procesado     TEXT,
            categoria_predicha  TEXT,
            confianza           REAL,
            estado              TEXT,
            clase_yolo          TEXT,
            confianza_yolo      REAL,
            accion_tomada       TEXT,
            fuente              TEXT DEFAULT 'pipeline',
            top3                JSONB,
            corregido           BOOLEAN DEFAULT FALSE,
            categoria_corregida TEXT
        );

        CREATE TABLE IF NOT EXISTS catalogo (
            id                  SERIAL PRIMARY KEY,
            texto_clave         TEXT NOT NULL UNIQUE,
            categoria_correcta  TEXT NOT NULL,
            fuente              TEXT DEFAULT 'correccion_humana',
            timestamp           TIMESTAMPTZ DEFAULT NOW(),
            n_veces_visto       INTEGER DEFAULT 1,
            confianza_promedio  REAL DEFAULT 1.0
        );

        CREATE INDEX IF NOT EXISTS idx_catalogo_texto
            ON catalogo(texto_clave);
    """)
    cur.close()
    _pg_cerrar(conn)


def _pg_registrar_evento(texto_ocr, texto_procesado, categoria_predicha,
                          confianza, estado, accion_tomada,
                          clase_yolo, confianza_yolo, top3, fuente) -> int:
    import json
    conn = _pg_conectar()
    cur  = conn.cursor()
    cur.execute("""
        INSERT INTO eventos (
            texto_ocr, texto_procesado, categoria_predicha,
            confianza, estado, clase_yolo, confianza_yolo,
            accion_tomada, fuente, top3
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        RETURNING id
    """, (texto_ocr, texto_procesado, categoria_predicha,
          confianza, estado, clase_yolo, confianza_yolo,
          accion_tomada, fuente, json.dumps(top3 or [])))
    evento_id = cur.fetchone()[0]
    cur.close()
    _pg_cerrar(conn)
    return evento_id


def _pg_registrar_correccion(evento_id, categoria_correcta):
    conn = _pg_conectar()
    cur  = conn.cursor()
    cur.execute("""
        UPDATE eventos
        SET corregido = TRUE, categoria_corregida = %s
        WHERE id = %s
    """, (categoria_correcta, evento_id))
    cur.close()
    _pg_cerrar(conn)


def _pg_buscar_catalogo(texto) -> dict | None:
    import re
    texto_lower = texto.lower()
    texto_lower = re.sub(r"[^a-záéíóúüñ\s]", " ", texto_lower)
    palabras    = texto_lower.split()
    palabras_largas = sorted(set(palabras), key=len, reverse=True)[:5]
    palabras_largas.sort()
    clave = " ".join(palabras_largas)

    conn = _pg_conectar()
    cur  = conn.cursor(cursor_factory=__import__("psycopg2").extras.RealDictCursor)
    cur.execute("SELECT * FROM catalogo WHERE texto_clave = %s", (clave,))
    row = cur.fetchone()
    if not row:
        # Búsqueda parcial
        cur.execute("SELECT * FROM catalogo")
        todos = cur.fetchall()
        palabras_set = set(clave.split())
        mejor = None
        mejor_score = 0
        for entrada in todos:
            coincidencias = len(palabras_set & set(entrada["texto_clave"].split()))
            if coincidencias >= 3 and coincidencias > mejor_score:
                mejor_score = coincidencias
                mejor = dict(entrada)
        row = mejor
    cur.close()
    _pg_cerrar(conn)
    return dict(row) if row else None


def _pg_guardar_catalogo(texto, categoria_correcta, fuente, confianza):
    import re
    texto_lower = texto.lower()
    texto_lower = re.sub(r"[^a-záéíóúüñ\s]", " ", texto_lower)
    palabras    = texto_lower.split()
    palabras_largas = sorted(set(palabras), key=len, reverse=True)[:5]
    palabras_largas.sort()
    clave = " ".join(palabras_largas)

    conn = _pg_conectar()
    cur  = conn.cursor(cursor_factory=__import__("psycopg2").extras.RealDictCursor)
    cur.execute("SELECT id, n_veces_visto, confianza_promedio FROM catalogo WHERE texto_clave = %s", (clave,))
    existente = cur.fetchone()
    if existente:
        n         = existente["n_veces_visto"]
        nueva_conf = round((existente["confianza_promedio"] * n + confianza) / (n + 1), 4)
        cur.execute("""
            UPDATE catalogo
            SET n_veces_visto = n_veces_visto + 1,
                categoria_correcta = %s,
                confianza_promedio = %s,
                timestamp = NOW()
            WHERE texto_clave = %s
        """, (categoria_correcta, nueva_conf, clave))
    else:
        cur.execute("""
            INSERT INTO catalogo (texto_clave, categoria_correcta, fuente, confianza_promedio)
            VALUES (%s, %s, %s, %s)
        """, (clave, categoria_correcta, fuente, confianza))
    cur.close()
    _pg_cerrar(conn)


def _pg_obtener_metricas() -> dict:
    conn = _pg_conectar()
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM eventos")
    total = cur.fetchone()[0]
    cur.execute("SELECT estado, COUNT(*) FROM eventos GROUP BY estado")
    por_estado = {r[0]: r[1] for r in cur.fetchall()}
    cur.execute("SELECT COUNT(*) FROM eventos WHERE corregido = TRUE")
    corregidos = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM catalogo")
    en_catalogo = cur.fetchone()[0]
    cur.execute("SELECT AVG(confianza) FROM eventos WHERE estado != 'no_reconocido'")
    conf = cur.fetchone()[0] or 0.0
    cur.close()
    _pg_cerrar(conn)
    return {
        "total_eventos": total,
        "corregidos": corregidos,
        "en_catalogo": en_catalogo,
        "confianza_promedio": round(conf, 4),
        "por_estado": por_estado,
    }


def _pg_eventos_recientes(n) -> list:
    conn = _pg_conectar()
    cur  = conn.cursor(cursor_factory=__import__("psycopg2").extras.RealDictCursor)
    cur.execute("SELECT * FROM eventos ORDER BY timestamp DESC LIMIT %s", (n,))
    rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    _pg_cerrar(conn)
    return rows


# Inicializar PostgreSQL si está configurado
if _usar_postgres():
    _pg_inicializar()