"""
BiblioRAPIRO — motor/base_datos.py
====================================
Gestión de la base de datos local SQLite.

Dos tablas:
  - eventos:  registro de cada clasificación realizada
  - catalogo: libros confirmados o corregidos por el bibliotecario

SQLite corre sin servidor — funciona igual en la PC de desarrollo
y en la Raspberry Pi. Cuando se migre al cloud se reemplaza por
PostgreSQL sin cambiar la interfaz de este módulo.

Uso:
    from motor.base_datos import BaseDatos

    db = BaseDatos()
    db.registrar_evento(...)
    db.buscar_en_catalogo(...)
    db.guardar_correccion(...)
"""

import sqlite3
import json
from pathlib import Path
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.parent
DB_PATH  = BASE_DIR / "biblirapiro.db"


# ─────────────────────────────────────────────────────────────────────
# CLASE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────

class BaseDatos:
    """
    Interfaz única para todas las operaciones de base de datos.
    Cada llamada abre y cierra la conexión para ser segura
    en entornos con múltiples accesos simultáneos.
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._inicializar()

    def _conectar(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row   # devuelve filas como dict
        conn.execute("PRAGMA journal_mode=WAL")  # escrituras concurrentes
        return conn

    def _inicializar(self):
        """Crea las tablas si no existen."""
        with self._conectar() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS eventos (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp           TEXT    NOT NULL,
                    texto_ocr           TEXT,
                    texto_procesado     TEXT,
                    categoria_predicha  TEXT,
                    confianza           REAL,
                    estado              TEXT,
                    clase_yolo          TEXT,
                    confianza_yolo      REAL,
                    accion_tomada       TEXT,
                    fuente              TEXT    DEFAULT 'pipeline',
                    top3                TEXT,
                    corregido           INTEGER DEFAULT 0,
                    categoria_corregida TEXT
                );

                CREATE TABLE IF NOT EXISTS catalogo (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    texto_clave       TEXT    NOT NULL UNIQUE,
                    categoria_correcta TEXT   NOT NULL,
                    fuente            TEXT    DEFAULT 'correccion_humana',
                    timestamp         TEXT    NOT NULL,
                    n_veces_visto     INTEGER DEFAULT 1,
                    confianza_promedio REAL   DEFAULT 1.0
                );

                CREATE INDEX IF NOT EXISTS idx_catalogo_texto
                    ON catalogo(texto_clave);

                CREATE INDEX IF NOT EXISTS idx_eventos_timestamp
                    ON eventos(timestamp);
            """)
        print(f"✅ Base de datos lista: {self.db_path}")

    # ─────────────────────────────────────────────────────────────────
    # EVENTOS
    # ─────────────────────────────────────────────────────────────────

    def registrar_evento(self,
                         texto_ocr:          str,
                         texto_procesado:    str,
                         categoria_predicha: str,
                         confianza:          float,
                         estado:             str,
                         accion_tomada:      str,
                         clase_yolo:         str   = None,
                         confianza_yolo:     float = None,
                         top3:               list  = None,
                         fuente:             str   = "pipeline") -> int:
        """
        Registra un evento de clasificación.
        Devuelve el ID del evento creado.
        """
        with self._conectar() as conn:
            cursor = conn.execute("""
                INSERT INTO eventos (
                    timestamp, texto_ocr, texto_procesado,
                    categoria_predicha, confianza, estado,
                    clase_yolo, confianza_yolo, accion_tomada,
                    fuente, top3
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                texto_ocr,
                texto_procesado,
                categoria_predicha,
                confianza,
                estado,
                clase_yolo,
                confianza_yolo,
                accion_tomada,
                fuente,
                json.dumps(top3 or [], ensure_ascii=False),
            ))
            return cursor.lastrowid

    def registrar_correccion_en_evento(self,
                                        evento_id:          int,
                                        categoria_correcta: str):
        """
        Marca un evento como corregido por el bibliotecario.
        """
        with self._conectar() as conn:
            conn.execute("""
                UPDATE eventos
                SET corregido = 1,
                    categoria_corregida = ?
                WHERE id = ?
            """, (categoria_correcta, evento_id))

    def obtener_eventos_recientes(self, n: int = 10) -> list:
        """Devuelve los N eventos más recientes."""
        with self._conectar() as conn:
            rows = conn.execute("""
                SELECT * FROM eventos
                ORDER BY timestamp DESC
                LIMIT ?
            """, (n,)).fetchall()
            return [dict(r) for r in rows]

    def obtener_metricas(self) -> dict:
        """
        Calcula métricas globales del sistema.
        Usadas por el monitoreo y para demostrar aprendizaje.
        """
        with self._conectar() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM eventos"
            ).fetchone()[0]

            por_estado = conn.execute("""
                SELECT estado, COUNT(*) as n
                FROM eventos
                GROUP BY estado
            """).fetchall()

            corregidos = conn.execute(
                "SELECT COUNT(*) FROM eventos WHERE corregido = 1"
            ).fetchone()[0]

            en_catalogo = conn.execute(
                "SELECT COUNT(*) FROM catalogo"
            ).fetchone()[0]

            conf_promedio = conn.execute(
                "SELECT AVG(confianza) FROM eventos WHERE estado != 'no_reconocido'"
            ).fetchone()[0] or 0.0

        return {
            "total_eventos":    total,
            "corregidos":       corregidos,
            "en_catalogo":      en_catalogo,
            "confianza_promedio": round(conf_promedio, 4),
            "por_estado": {r["estado"]: r["n"] for r in por_estado},
        }

    # ─────────────────────────────────────────────────────────────────
    # CATÁLOGO — aprendizaje por retroalimentación
    # ─────────────────────────────────────────────────────────────────

    def _normalizar_clave(self, texto: str) -> str:
        """
        Genera una clave normalizada del texto para búsqueda en catálogo.
        Toma las primeras N palabras más largas como identificador
        (las palabras cortas son ruido y varían entre lecturas OCR).
        """
        import re
        texto = texto.lower()
        texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
        palabras = texto.split()
        # Tomar las 5 palabras más largas — son las más identificativas
        palabras_largas = sorted(set(palabras), key=len, reverse=True)[:5]
        palabras_largas.sort()   # orden alfabético para consistencia
        return " ".join(palabras_largas)

    def buscar_en_catalogo(self, texto: str) -> dict | None:
        """
        Busca si un texto similar fue visto y corregido antes.

        Estrategia de búsqueda:
        1. Clave exacta normalizada
        2. Coincidencia parcial: al menos 3 palabras clave en común

        Devuelve el registro del catálogo o None si no hay coincidencia.
        """
        clave = self._normalizar_clave(texto)

        with self._conectar() as conn:
            # Búsqueda exacta por clave normalizada
            row = conn.execute("""
                SELECT * FROM catalogo
                WHERE texto_clave = ?
                ORDER BY n_veces_visto DESC
                LIMIT 1
            """, (clave,)).fetchone()

            if row:
                return dict(row)

            # Búsqueda parcial: buscar entradas que compartan
            # al menos 3 palabras con la clave actual
            palabras_clave = set(clave.split())
            todos = conn.execute(
                "SELECT * FROM catalogo"
            ).fetchall()

            mejor_coincidencia = None
            mejor_score        = 0

            for entrada in todos:
                palabras_entrada = set(entrada["texto_clave"].split())
                coincidencias    = len(palabras_clave & palabras_entrada)
                if coincidencias >= 3 and coincidencias > mejor_score:
                    mejor_score        = coincidencias
                    mejor_coincidencia = dict(entrada)

            return mejor_coincidencia

    def guardar_en_catalogo(self,
                             texto:             str,
                             categoria_correcta: str,
                             fuente:            str = "correccion_humana",
                             confianza:         float = 1.0):
        """
        Guarda o actualiza una entrada en el catálogo.
        Si el texto ya existe, incrementa el contador de veces visto
        y actualiza la confianza promedio.
        """
        clave = self._normalizar_clave(texto)

        with self._conectar() as conn:
            existente = conn.execute(
                "SELECT id, n_veces_visto, confianza_promedio FROM catalogo WHERE texto_clave = ?",
                (clave,)
            ).fetchone()

            if existente:
                # Actualizar: promedio ponderado de confianza
                n       = existente["n_veces_visto"]
                conf_prev = existente["confianza_promedio"]
                nueva_conf = round((conf_prev * n + confianza) / (n + 1), 4)

                conn.execute("""
                    UPDATE catalogo
                    SET n_veces_visto      = n_veces_visto + 1,
                        categoria_correcta = ?,
                        confianza_promedio = ?,
                        timestamp          = ?
                    WHERE texto_clave = ?
                """, (categoria_correcta, nueva_conf,
                      datetime.now().isoformat(), clave))
                print(f"  📚 Catálogo actualizado: '{clave[:40]}' → {categoria_correcta} (visto {n+1}x)")
            else:
                conn.execute("""
                    INSERT INTO catalogo
                        (texto_clave, categoria_correcta, fuente, timestamp, confianza_promedio)
                    VALUES (?, ?, ?, ?, ?)
                """, (clave, categoria_correcta, fuente,
                      datetime.now().isoformat(), confianza))
                print(f"  📚 Nuevo en catálogo: '{clave[:40]}' → {categoria_correcta}")

    def listar_catalogo(self) -> list:
        """Devuelve todos los registros del catálogo."""
        with self._conectar() as conn:
            rows = conn.execute("""
                SELECT * FROM catalogo
                ORDER BY n_veces_visto DESC, timestamp DESC
            """).fetchall()
            return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────────────
# MODO STANDALONE — inspección de la base de datos
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nBiblioRAPIRO — Inspección de base de datos")
    print("─" * 45)

    db = BaseDatos()

    metricas = db.obtener_metricas()
    print(f"\nMétricas actuales:")
    print(f"  Total eventos     : {metricas['total_eventos']}")
    print(f"  Corregidos        : {metricas['corregidos']}")
    print(f"  En catálogo       : {metricas['en_catalogo']}")
    print(f"  Confianza promedio: {metricas['confianza_promedio']}")
    print(f"  Por estado        : {metricas['por_estado']}")

    catalogo = db.listar_catalogo()
    if catalogo:
        print(f"\nCatálogo ({len(catalogo)} entradas):")
        for entrada in catalogo:
            print(f"  [{entrada['n_veces_visto']}x] {entrada['texto_clave'][:40]:40s} → {entrada['categoria_correcta']}")
    else:
        print("\nCatálogo vacío — aún no hay correcciones registradas")

    eventos = db.obtener_eventos_recientes(5)
    if eventos:
        print(f"\nÚltimos {len(eventos)} eventos:")
        for e in eventos:
            corr = f" → CORREGIDO: {e['categoria_corregida']}" if e['corregido'] else ""
            print(f"  [{e['timestamp'][:19]}] {e['estado']:15s} {e['categoria_predicha']}{corr}")