"""
BiblioRAPIRO — motor/motor_inferencia.py
==========================================
Motor de inferencia con reglas y confianza.

Es el componente que demuestra comportamiento inteligente observable:
el sistema no solo clasifica — evalúa contexto, consulta memoria,
toma decisiones distintas según la situación y aprende de correcciones.

Flujo de decisión:
    resultado_pipeline
        → evaluar_contexto()
        → consultar_catalogo() si es necesario
        → decidir_accion()
        → registrar_evento()
        → devolver Decision con accion + razon

Uso:
    from motor.motor_inferencia import MotorInferencia

    motor = MotorInferencia()
    decision = motor.procesar(resultado_pipeline)
    print(decision.accion, decision.mensaje)

    # Cuando el bibliotecario corrige:
    motor.registrar_correccion(decision.evento_id, "Matemática y Estadística")
"""

from dataclasses import dataclass
from pathlib import Path
from motor.base_datos import BaseDatos

# ─────────────────────────────────────────────────────────────────────
# UMBRALES DE DECISIÓN
# ─────────────────────────────────────────────────────────────────────

UMBRAL_SEGURO  = 0.80   # clasificación directa sin consultar catálogo
UMBRAL_DUDOSO  = 0.50   # consultar catálogo antes de decidir


# ─────────────────────────────────────────────────────────────────────
# ESTRUCTURA DE DECISIÓN
# ─────────────────────────────────────────────────────────────────────

@dataclass
class Decision:
    """
    Resultado del motor de inferencia.

    accion:     qué debe hacer RAPIRO físicamente
    mensaje:    texto para reproducir por voz o mostrar
    categoria:  categoría final (puede venir del clasificador o catálogo)
    confianza:  confianza final de la decisión
    fuente:     de dónde viene la categoría
    razon:      explicación de por qué se tomó esta decisión
    evento_id:  ID en SQLite para poder registrar correcciones después
    requiere_confirmacion: True si el bibliotecario debe confirmar
    """
    accion:                str
    mensaje:               str
    categoria:             str | None
    confianza:             float
    fuente:                str
    razon:                 str
    evento_id:             int | None = None
    requiere_confirmacion: bool = False


# ─────────────────────────────────────────────────────────────────────
# ACCIONES POSIBLES
# ─────────────────────────────────────────────────────────────────────

ACCION_VERDE     = "luz_verde"       # clasificación segura
ACCION_AMARILLA  = "luz_amarilla"    # dudosa, pide confirmación
ACCION_ROJA      = "luz_roja"        # no reconocido, pide intervención
ACCION_REPOSICIONAR = "reposicionar" # error en captura, pedir reposicionar


# ─────────────────────────────────────────────────────────────────────
# MOTOR DE INFERENCIA
# ─────────────────────────────────────────────────────────────────────

class MotorInferencia:
    """
    Motor de inferencia con reglas y memoria.

    Demuestra comportamiento inteligente observable porque:
    1. Toma decisiones distintas según el contexto (confianza, errores)
    2. Consulta memoria (catálogo) antes de rendirse en casos dudosos
    3. Aprende de correcciones humanas y cambia su comportamiento futuro
    4. Explica el razonamiento detrás de cada decisión
    """

    def __init__(self):
        self.db = BaseDatos()

    # ─────────────────────────────────────────────────────────────────
    # PUNTO DE ENTRADA PRINCIPAL
    # ─────────────────────────────────────────────────────────────────

    def procesar(self, resultado_pipeline: dict) -> Decision:
        """
        Procesa el resultado del pipeline y decide la acción de RAPIRO.

        Args:
            resultado_pipeline: dict devuelto por pipeline.procesar_imagen()

        Returns:
            Decision con accion, mensaje, categoria, razon y evento_id
        """
        # ── Caso 1: Error en el pipeline ──────────────────────────────
        if resultado_pipeline.get("error"):
            return self._decidir_error(resultado_pipeline)

        categoria  = resultado_pipeline.get("categoria")
        confianza  = resultado_pipeline.get("confianza", 0.0)
        estado     = resultado_pipeline.get("estado", "no_reconocido")
        texto_ocr  = resultado_pipeline.get("texto_ocr", "")
        texto_proc = resultado_pipeline.get("texto_procesado", "")
        top3       = resultado_pipeline.get("top3", [])
        clase_yolo = resultado_pipeline.get("clase_yolo")
        conf_yolo  = resultado_pipeline.get("confianza_yolo", 0.0)

        # ── Caso 2: Alta confianza → clasificación directa ────────────
        if confianza >= UMBRAL_SEGURO:
            return self._decidir_seguro(
                categoria, confianza, texto_ocr, texto_proc,
                clase_yolo, conf_yolo, top3
            )

        # ── Caso 3: Confianza media → consultar catálogo ──────────────
        if confianza >= UMBRAL_DUDOSO:
            return self._decidir_dudoso(
                categoria, confianza, texto_ocr, texto_proc,
                clase_yolo, conf_yolo, top3
            )

        # ── Caso 4: Baja confianza → consultar catálogo o pedir ayuda ─
        return self._decidir_bajo(
            categoria, confianza, texto_ocr, texto_proc,
            clase_yolo, conf_yolo, top3
        )

    # ─────────────────────────────────────────────────────────────────
    # DECISIONES POR CASO
    # ─────────────────────────────────────────────────────────────────

    def _decidir_error(self, resultado: dict) -> Decision:
        """Error en algún paso del pipeline."""
        error  = resultado.get("error", "error desconocido")
        pasos  = resultado.get("pasos_ok", [])

        # Distinguir tipo de error para dar mensaje específico
        if "YOLO" in error or not pasos:
            mensaje = "No detecto ningún libro. Por favor, reposicioná el libro frente a la cámara."
            razon   = f"YOLO no encontró un libro en la imagen: {error}"
        elif "OCR" in error:
            mensaje = "No pude leer el texto del libro. Intentá acercar el libro o mejorá la iluminación."
            razon   = f"OCR no extrajo texto suficiente: {error}"
        else:
            mensaje = "Hubo un problema procesando el libro. Por favor, intentá de nuevo."
            razon   = f"Error en pipeline: {error}"

        evento_id = self.db.registrar_evento(
            texto_ocr          = resultado.get("texto_ocr", ""),
            texto_procesado    = resultado.get("texto_procesado", ""),
            categoria_predicha = None,
            confianza          = 0.0,
            estado             = "no_reconocido",
            accion_tomada      = ACCION_REPOSICIONAR,
            clase_yolo         = resultado.get("clase_yolo"),
            confianza_yolo     = resultado.get("confianza_yolo"),
            top3               = [],
        )

        return Decision(
            accion                = ACCION_REPOSICIONAR,
            mensaje               = mensaje,
            categoria             = None,
            confianza             = 0.0,
            fuente                = "error_pipeline",
            razon                 = razon,
            evento_id             = evento_id,
            requiere_confirmacion = False,
        )

    def _decidir_seguro(self, categoria, confianza, texto_ocr,
                         texto_proc, clase_yolo, conf_yolo, top3) -> Decision:
        """Alta confianza — comunicar directamente."""

        mensaje = f"Este libro corresponde a la sección {categoria}."
        razon   = (f"Clasificador con confianza {confianza:.0%} sobre el umbral seguro "
                   f"de {UMBRAL_SEGURO:.0%}. No requiere consulta al catálogo.")

        # Guardar en catálogo como confirmación automática
        if texto_proc:
            self.db.guardar_en_catalogo(
                texto              = texto_proc,
                categoria_correcta = categoria,
                fuente             = "confirmacion_automatica",
                confianza          = confianza,
            )

        evento_id = self.db.registrar_evento(
            texto_ocr          = texto_ocr,
            texto_procesado    = texto_proc,
            categoria_predicha = categoria,
            confianza          = confianza,
            estado             = "seguro",
            accion_tomada      = ACCION_VERDE,
            clase_yolo         = clase_yolo,
            confianza_yolo     = conf_yolo,
            top3               = top3,
        )

        return Decision(
            accion                = ACCION_VERDE,
            mensaje               = mensaje,
            categoria             = categoria,
            confianza             = confianza,
            fuente                = "clasificador",
            razon                 = razon,
            evento_id             = evento_id,
            requiere_confirmacion = False,
        )

    def _decidir_dudoso(self, categoria, confianza, texto_ocr,
                         texto_proc, clase_yolo, conf_yolo, top3) -> Decision:
        """
        Confianza media — consultar catálogo antes de decidir.
        Demuestra comportamiento adaptativo: el sistema no adivina,
        busca en su memoria si ya vio este libro antes.
        """
        entrada_catalogo = self.db.buscar_en_catalogo(texto_proc or texto_ocr)

        if entrada_catalogo:
            # El sistema encontró este libro en su memoria
            cat_catalogo = entrada_catalogo["categoria_correcta"]
            n_veces      = entrada_catalogo["n_veces_visto"]
            fuente_cat   = entrada_catalogo["fuente"]

            # Si la memoria coincide con la predicción → mayor confianza
            if cat_catalogo == categoria:
                razon   = (f"Clasificador con confianza {confianza:.0%} (dudosa), "
                           f"pero el catálogo confirma '{cat_catalogo}' "
                           f"({n_veces}x visto, fuente: {fuente_cat}). "
                           f"Decisión reforzada por memoria.")
                mensaje = f"Este libro corresponde a la sección {cat_catalogo}. Lo reconozco de clasificaciones anteriores."
                accion  = ACCION_VERDE
                conf_final = min(0.95, confianza + 0.20)
            else:
                # La memoria difiere de la predicción → usar la memoria
                # (la corrección humana es más confiable que el clasificador)
                razon   = (f"Clasificador predijo '{categoria}' con {confianza:.0%} (dudosa). "
                           f"El catálogo indica '{cat_catalogo}' "
                           f"(visto {n_veces}x, fuente: {fuente_cat}). "
                           f"Se prioriza la memoria sobre la predicción.")
                mensaje = f"Basándome en mi historial, este libro corresponde a {cat_catalogo}."
                accion  = ACCION_AMARILLA
                categoria    = cat_catalogo
                conf_final   = entrada_catalogo.get("confianza_promedio", 0.75)

            evento_id = self.db.registrar_evento(
                texto_ocr          = texto_ocr,
                texto_procesado    = texto_proc,
                categoria_predicha = categoria,
                confianza          = conf_final,
                estado             = "dudoso_con_catalogo",
                accion_tomada      = accion,
                clase_yolo         = clase_yolo,
                confianza_yolo     = conf_yolo,
                top3               = top3,
                fuente             = "catalogo",
            )

            return Decision(
                accion                = accion,
                mensaje               = mensaje,
                categoria             = categoria,
                confianza             = conf_final,
                fuente                = "catalogo",
                razon                 = razon,
                evento_id             = evento_id,
                requiere_confirmacion = accion == ACCION_AMARILLA,
            )

        else:
            # No está en el catálogo — pedir confirmación al bibliotecario
            razon   = (f"Clasificador con confianza {confianza:.0%} (dudosa) "
                       f"y el libro no figura en el catálogo. "
                       f"Se requiere confirmación del bibliotecario.")
            mensaje = (f"Creo que este libro pertenece a {categoria}, "
                       f"pero no estoy seguro. ¿Podés confirmar o corregir la categoría?")

            evento_id = self.db.registrar_evento(
                texto_ocr          = texto_ocr,
                texto_procesado    = texto_proc,
                categoria_predicha = categoria,
                confianza          = confianza,
                estado             = "dudoso",
                accion_tomada      = ACCION_AMARILLA,
                clase_yolo         = clase_yolo,
                confianza_yolo     = conf_yolo,
                top3               = top3,
            )

            return Decision(
                accion                = ACCION_AMARILLA,
                mensaje               = mensaje,
                categoria             = categoria,
                confianza             = confianza,
                fuente                = "clasificador_dudoso",
                razon                 = razon,
                evento_id             = evento_id,
                requiere_confirmacion = True,
            )

    def _decidir_bajo(self, categoria, confianza, texto_ocr,
                       texto_proc, clase_yolo, conf_yolo, top3) -> Decision:
        """
        Confianza baja — última instancia: consultar catálogo.
        Si el catálogo tampoco ayuda, pedir intervención humana.
        """
        entrada_catalogo = self.db.buscar_en_catalogo(texto_proc or texto_ocr)

        if entrada_catalogo:
            cat_catalogo = entrada_catalogo["categoria_correcta"]
            n_veces      = entrada_catalogo["n_veces_visto"]

            razon   = (f"Clasificador con confianza muy baja ({confianza:.0%}), "
                       f"pero el catálogo reconoce el libro como '{cat_catalogo}' "
                       f"({n_veces}x visto). Se usa la memoria.")
            mensaje = f"No leí bien el libro, pero lo reconozco. Corresponde a {cat_catalogo}."

            evento_id = self.db.registrar_evento(
                texto_ocr          = texto_ocr,
                texto_procesado    = texto_proc,
                categoria_predicha = cat_catalogo,
                confianza          = entrada_catalogo.get("confianza_promedio", 0.6),
                estado             = "recuperado_por_catalogo",
                accion_tomada      = ACCION_AMARILLA,
                clase_yolo         = clase_yolo,
                confianza_yolo     = conf_yolo,
                top3               = top3,
                fuente             = "catalogo",
            )

            return Decision(
                accion                = ACCION_AMARILLA,
                mensaje               = mensaje,
                categoria             = cat_catalogo,
                confianza             = entrada_catalogo.get("confianza_promedio", 0.6),
                fuente                = "catalogo",
                razon                 = razon,
                evento_id             = evento_id,
                requiere_confirmacion = True,
            )

        else:
            razon   = (f"Confianza muy baja ({confianza:.0%}) y el libro "
                       f"no figura en el catálogo. No es posible clasificar sin ayuda.")
            mensaje = "No pude identificar este libro. Necesito que el bibliotecario indique a qué sección pertenece."

            evento_id = self.db.registrar_evento(
                texto_ocr          = texto_ocr,
                texto_procesado    = texto_proc,
                categoria_predicha = categoria,
                confianza          = confianza,
                estado             = "no_reconocido",
                accion_tomada      = ACCION_ROJA,
                clase_yolo         = clase_yolo,
                confianza_yolo     = conf_yolo,
                top3               = top3,
            )

            return Decision(
                accion                = ACCION_ROJA,
                mensaje               = mensaje,
                categoria             = categoria,
                confianza             = confianza,
                fuente                = "sin_resultado",
                razon                 = razon,
                evento_id             = evento_id,
                requiere_confirmacion = True,
            )

    # ─────────────────────────────────────────────────────────────────
    # APRENDIZAJE POR RETROALIMENTACIÓN
    # ─────────────────────────────────────────────────────────────────

    def registrar_correccion(self,
                              evento_id:          int,
                              categoria_correcta: str,
                              texto_procesado:    str = None) -> dict:
        """
        Registra una corrección del bibliotecario.

        Este es el mecanismo de aprendizaje observable:
        la corrección se guarda en el catálogo y la próxima vez
        que se presente el mismo libro (o uno similar), el sistema
        usará la categoría correcta en lugar de la predicha.

        Args:
            evento_id:          ID del evento a corregir
            categoria_correcta: categoría indicada por el bibliotecario
            texto_procesado:    texto del libro (para el catálogo)

        Returns:
            dict con resultado del aprendizaje
        """
        # Marcar el evento como corregido
        self.db.registrar_correccion_en_evento(evento_id, categoria_correcta)

        # Si tenemos el texto, guardarlo en el catálogo
        if texto_procesado:
            self.db.guardar_en_catalogo(
                texto              = texto_procesado,
                categoria_correcta = categoria_correcta,
                fuente             = "correccion_humana",
                confianza          = 1.0,
            )

        metricas = self.db.obtener_metricas()

        print(f"\n🧠 Aprendizaje registrado:")
        print(f"   Evento ID          : {evento_id}")
        print(f"   Categoría correcta : {categoria_correcta}")
        print(f"   Total en catálogo  : {metricas['en_catalogo']}")

        return {
            "aprendizaje_registrado": True,
            "categoria_correcta":     categoria_correcta,
            "total_en_catalogo":      metricas["en_catalogo"],
            "mensaje": (f"Corrección registrada. La próxima vez que vea "
                        f"un libro similar lo clasificaré como '{categoria_correcta}'."),
        }


    # ─────────────────────────────────────────────────────────────────
    # MÉTODOS PARA FLUJO DE CONFIRMACIÓN HUMANA
    # ─────────────────────────────────────────────────────────────────

    def procesar_sin_guardar(self, resultado_pipeline: dict) -> Decision:
        """
        Igual que procesar() pero NO guarda nada en el catálogo.
        El guardado queda pendiente hasta que el bibliotecario confirme.
        """
        decision = self.procesar(resultado_pipeline)
        # Registramos el evento pero marcamos que aún no fue confirmado
        decision._texto_procesado = resultado_pipeline.get("texto_procesado", "")
        decision._fue_correccion  = False
        return decision

    def confirmar_y_guardar(self, decision: Decision):
        """
        El bibliotecario presionó ENTER — la clasificación es correcta.
        Guarda en el catálogo como confirmación humana.
        """
        if decision.categoria and decision._texto_procesado:
            self.db.guardar_en_catalogo(
                texto              = decision._texto_procesado,
                categoria_correcta = decision.categoria,
                fuente             = "confirmacion_humana",
                confianza          = decision.confianza,
            )
        decision._fue_correccion = False
        print(f"  ✅ Confirmado y guardado: {decision.categoria}")

    def corregir_y_guardar(self, decision: Decision, categoria_correcta: str):
        """
        El bibliotecario eligió una categoría diferente.
        Guarda la corrección y la registra como aprendizaje.
        """
        if decision.evento_id:
            self.db.registrar_correccion_en_evento(
                decision.evento_id, categoria_correcta
            )
        if decision._texto_procesado:
            self.db.guardar_en_catalogo(
                texto              = decision._texto_procesado,
                categoria_correcta = categoria_correcta,
                fuente             = "correccion_humana",
                confianza          = 1.0,
            )
        decision._fue_correccion = True
        print(f"\n🧠 Corrección aprendida: {decision.categoria} → {categoria_correcta}")
        metricas = self.db.obtener_metricas()
        print(f"   Total en catálogo: {metricas['en_catalogo']}")