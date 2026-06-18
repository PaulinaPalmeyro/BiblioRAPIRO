"""
BiblioRAPIRO — clasificador/preprocesar_ocr.py
===============================================
Preprocesamiento semántico del texto extraído por OCR.

Aplica dos capas de mejora antes de pasar el texto al clasificador:
  1. Corrección ortográfica — corrige errores típicos del OCR
  2. Expansión semántica   — enriquece el texto con términos relacionados

Esto permite que el clasificador reciba texto más limpio y completo
aunque el OCR haya cometido errores tipográficos.

Flujo completo:
    OCR → preprocesar_ocr() → clasificar_texto() → categoría

Uso como módulo:
    from clasificador.preprocesar_ocr import preprocesar_ocr

    texto_mejorado = preprocesar_ocr("programacin algoritrnos python")
    # → "programación algoritmos python software código estructuras datos"

Uso standalone:
    python clasificador/preprocesar_ocr.py --texto "programacin algoritrnos python"
"""

import re
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# EXPANSIÓN SEMÁNTICA — diccionario de términos por categoría
# ─────────────────────────────────────────────────────────────────────
# Cuando el OCR detecta una palabra clave de una categoría,
# el sistema agrega términos relacionados para reforzar la señal.
# Esto compensa palabras que el OCR no pudo leer correctamente.
#
# Diseñado en base a las 10 categorías del dataset propio.

EXPANSION_SEMANTICA = {
    # Informática
    "python":          ["programación", "software", "código", "algoritmos"],
    "java":            ["programación", "software", "orientado objetos"],
    "javascript":      ["programación", "web", "desarrollo", "software"],
    "algoritmo":       ["programación", "informática", "computación"],
    "algoritmos":      ["programación", "informática", "computación"],
    "programación":    ["software", "código", "informática", "sistemas"],
    "software":        ["programación", "sistemas", "informática", "código"],
    "base":            [],   # "base de datos" se maneja con bigrama
    "datos":           ["información", "sistema", "base", "informática"],
    "redes":           ["computadoras", "comunicación", "sistemas", "informática"],
    "sistema":         ["informática", "software", "computación"],
    "sistemas":        ["informática", "software", "computación"],
    "inteligencia":    ["artificial", "machine learning", "algoritmos", "computación"],
    "artificial":      ["inteligencia", "algoritmos", "redes neuronales"],
    "compilador":      ["programación", "lenguaje", "informática"],
    "ciberseguridad":  ["seguridad", "informática", "redes", "sistemas"],

    # Administración
    "administración":  ["gestión", "empresa", "organización", "negocios"],
    "gestión":         ["administración", "empresa", "dirección", "organización"],
    "empresa":         ["administración", "negocios", "gestión", "organización"],
    "marketing":       ["ventas", "mercado", "comercial", "administración"],
    "contabilidad":    ["finanzas", "costos", "balance", "administración"],
    "finanzas":        ["economía", "inversión", "contabilidad", "administración"],
    "economía":        ["finanzas", "mercado", "administración", "negocios"],
    "emprendimiento":  ["negocios", "startup", "empresa", "administración"],
    "liderazgo":       ["gestión", "management", "dirección", "administración"],
    "logística":       ["cadena", "suministro", "operaciones", "administración"],

    # Derecho
    "derecho":         ["ley", "jurídico", "legal", "normativa", "legislación"],
    "ley":             ["derecho", "normativa", "legislación", "jurídico"],
    "código":          ["civil", "penal", "derecho", "legal", "normativa"],
    "contrato":        ["derecho", "civil", "obligaciones", "legal"],
    "penal":           ["derecho", "delito", "crimen", "sanción", "proceso"],
    "constitución":    ["derecho", "constitucional", "derechos", "estado"],
    "jurídico":        ["derecho", "legal", "normativa", "legislación"],
    "tribunal":        ["derecho", "justicia", "proceso", "judicial"],
    "legislación":     ["derecho", "ley", "normativa", "jurídico"],

    # Medicina
    "medicina":        ["salud", "clínica", "paciente", "diagnóstico", "tratamiento"],
    "salud":           ["medicina", "enfermedad", "diagnóstico", "clínica"],
    "anatomía":        ["medicina", "cuerpo", "fisiología", "biología"],
    "fisiología":      ["medicina", "anatomía", "cuerpo", "biología"],
    "farmacología":    ["medicina", "fármaco", "tratamiento", "terapia"],
    "cirugía":         ["medicina", "quirúrgico", "operación", "clínica"],
    "enfermería":      ["salud", "paciente", "cuidados", "medicina"],
    "diagnóstico":     ["medicina", "clínica", "síntoma", "tratamiento"],
    "patología":       ["medicina", "enfermedad", "diagnóstico", "clínica"],

    # Ingeniería Civil
    "estructura":      ["resistencia", "hormigón", "construcción", "ingeniería"],
    "hormigón":        ["construcción", "estructura", "resistencia", "civil"],
    "construcción":    ["ingeniería", "edificio", "estructura", "civil"],
    "arquitectura":    ["diseño", "edificio", "construcción", "urbanismo"],
    "hidráulica":      ["fluidos", "agua", "obras", "ingeniería civil"],
    "topografía":      ["geodesia", "medición", "terreno", "ingeniería"],
    "urbanismo":       ["ciudad", "planificación", "arquitectura", "diseño"],
    "geotecnia":       ["suelo", "fundación", "terreno", "ingeniería civil"],

    # Psicología
    "psicología":      ["conducta", "mente", "cognitivo", "terapia", "social"],
    "conducta":        ["psicología", "comportamiento", "cognitivo"],
    "cognición":       ["psicología", "mente", "aprendizaje", "cognitivo"],
    "terapia":         ["psicología", "tratamiento", "clínica", "salud mental"],
    "sociología":      ["sociedad", "social", "cultura", "psicología"],
    "aprendizaje":     ["educación", "psicología", "cognitivo", "pedagogía"],
    "neuropsicología": ["cerebro", "psicología", "neurología", "cognitivo"],

    # Matemática
    "cálculo":         ["matemática", "análisis", "función", "derivada", "integral"],
    "álgebra":         ["matemática", "matriz", "vector", "lineal"],
    "estadística":     ["probabilidad", "matemática", "datos", "inferencia"],
    "probabilidad":    ["estadística", "matemática", "distribución"],
    "ecuación":        ["matemática", "álgebra", "análisis", "función"],
    "integral":        ["cálculo", "matemática", "análisis", "función"],
    "derivada":        ["cálculo", "matemática", "análisis", "función"],
    "optimización":    ["matemática", "operaciones", "cálculo"],

    # Física y Química
    "física":          ["mecánica", "energía", "campo", "fuerza", "electromagnetismo"],
    "química":         ["reacción", "molécula", "átomo", "orgánica", "inorgánica"],
    "mecánica":        ["física", "fuerza", "movimiento", "energía"],
    "electromagnetismo": ["física", "campo", "onda", "electricidad"],
    "termodinámica":   ["física", "calor", "energía", "temperatura"],
    "orgánica":        ["química", "carbono", "molécula", "reacción"],
    "inorgánica":      ["química", "elemento", "compuesto", "reacción"],
    "átomo":           ["química", "física", "molécula", "partícula"],

    # Biología
    "biología":        ["célula", "genética", "evolución", "organismo", "vida"],
    "célula":          ["biología", "genética", "molecular", "organismo"],
    "genética":        ["biología", "ADN", "evolución", "molecular", "herencia"],
    "ecología":        ["medio ambiente", "ecosistema", "biología", "especie"],
    "evolución":       ["biología", "especie", "genética", "darwin"],
    "microbiología":   ["bacteria", "virus", "biología", "patógeno"],
    "biotecnología":   ["biología", "molecular", "genética", "ingeniería"],
    "biodiversidad":   ["ecología", "especie", "medio ambiente", "biología"],
    "ecosistema":      ["ecología", "biología", "medio ambiente", "especie"],

    # Literatura
    "literatura":      ["novela", "poesía", "narrativa", "autor", "obra"],
    "novela":          ["literatura", "narrativa", "ficción", "autor"],
    "poesía":          ["literatura", "verso", "lírica", "autor"],
    "lingüística":     ["lenguaje", "gramática", "idioma", "literatura"],
    "filosofía":       ["pensamiento", "ética", "lógica", "humanidades"],
    "historia":        ["humanidades", "cultura", "civilización", "pasado"],
    "comunicación":    ["periodismo", "medios", "lenguaje", "humanidades"],
}

# ─────────────────────────────────────────────────────────────────────
# INICIALIZACIÓN DEL CORRECTOR ORTOGRÁFICO (una sola vez)
# ─────────────────────────────────────────────────────────────────────

_corrector = None
_corrector_cargado = False


def _cargar_corrector():
    """Carga el corrector ortográfico en español."""
    global _corrector, _corrector_cargado
    if _corrector_cargado:
        return
    from spellchecker import SpellChecker
    _corrector = SpellChecker(language="es")
    _corrector_cargado = True


# ─────────────────────────────────────────────────────────────────────
# FUNCIONES DE PREPROCESAMIENTO
# ─────────────────────────────────────────────────────────────────────

def _limpiar_basico(texto: str) -> str:
    """Limpieza básica antes de la corrección."""
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    texto = texto.replace("|", " ")
    texto = re.sub(r"http\S+", " ", texto)
    texto = re.sub(r"\b\d{9,}\b", " ", texto)
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def _corregir_ortografia(palabras: list) -> tuple:
    """
    Corrige palabras mal escritas por el OCR.

    Args:
        palabras: lista de palabras ya en minúsculas

    Returns:
        (palabras_corregidas, n_correcciones)
    """
    _cargar_corrector()

    # Palabras muy cortas o que ya están bien no se tocan
    palabras_corregidas = []
    n_correcciones = 0

    for palabra in palabras:
        if len(palabra) <= 3:
            # Palabras cortas: no corregir (muchos falsos positivos)
            palabras_corregidas.append(palabra)
            continue

        # pyspellchecker devuelve un set de palabras desconocidas
        desconocidas = _corrector.unknown([palabra])
        if not desconocidas:
            # La palabra está en el diccionario — no tocar
            palabras_corregidas.append(palabra)
        else:
            # Buscar la corrección más probable
            correccion = _corrector.correction(palabra)
            if correccion and correccion != palabra:
                palabras_corregidas.append(correccion)
                n_correcciones += 1
            else:
                # No hay corrección clara — mantener original
                palabras_corregidas.append(palabra)

    return palabras_corregidas, n_correcciones


def _expandir_semanticamente(palabras: list) -> list:
    """
    Agrega términos relacionados para palabras clave temáticas.
    Usa el diccionario EXPANSION_SEMANTICA definido arriba.

    Args:
        palabras: lista de palabras (ya corregidas)

    Returns:
        lista extendida con términos adicionales (sin duplicados)
    """
    palabras_set    = set(palabras)
    palabras_extra  = []

    for palabra in palabras:
        terminos_relacionados = EXPANSION_SEMANTICA.get(palabra, [])
        for termino in terminos_relacionados:
            # Agregar solo si no está ya en el texto
            termino_limpio = termino.strip()
            if termino_limpio and termino_limpio not in palabras_set:
                palabras_extra.append(termino_limpio)
                palabras_set.add(termino_limpio)

    return palabras + palabras_extra


# ─────────────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL
# ─────────────────────────────────────────────────────────────────────

def preprocesar_ocr(texto_crudo: str, verbose: bool = False) -> dict:
    """
    Aplica corrección ortográfica y expansión semántica al texto del OCR.

    Args:
        texto_crudo: texto tal como lo devuelve EasyOCR
        verbose:     si True, imprime el detalle de cada paso

    Returns:
        dict con:
            texto_final      → string listo para clasificar_texto()
            texto_original   → texto de entrada limpiado
            n_correcciones   → cuántas palabras fueron corregidas
            palabras_agregadas → términos agregados por expansión semántica
            valido           → False si el texto es demasiado corto o vacío
    """
    resultado_vacio = {
        "texto_final":        "",
        "texto_original":     texto_crudo,
        "n_correcciones":     0,
        "palabras_agregadas": [],
        "valido":             False,
    }

    if not texto_crudo or not isinstance(texto_crudo, str):
        return resultado_vacio

    # ── Paso 1: limpieza básica ───────────────────────────────────────
    texto_limpio = _limpiar_basico(texto_crudo)
    if not texto_limpio.strip():
        return resultado_vacio

    palabras = texto_limpio.split()
    if len(palabras) < 2:
        resultado_vacio["valido"] = False
        return resultado_vacio

    if verbose:
        print(f"  Texto original limpio  : {texto_limpio}")

    # ── Paso 2: corrección ortográfica ───────────────────────────────
    palabras_corregidas, n_correcciones = _corregir_ortografia(palabras)

    if verbose and n_correcciones > 0:
        print(f"  Correcciones aplicadas : {n_correcciones}")
        for orig, corr in zip(palabras, palabras_corregidas):
            if orig != corr:
                print(f"    '{orig}' → '{corr}'")

    # ── Paso 3: expansión semántica ───────────────────────────────────
    palabras_antes    = set(palabras_corregidas)
    palabras_expandidas = _expandir_semanticamente(palabras_corregidas)
    palabras_nuevas   = [p for p in palabras_expandidas if p not in palabras_antes]

    if verbose and palabras_nuevas:
        print(f"  Términos agregados     : {palabras_nuevas}")

    # ── Resultado final ───────────────────────────────────────────────
    texto_final = " ".join(palabras_expandidas)

    return {
        "texto_final":         texto_final,
        "texto_original":      texto_limpio,
        "n_correcciones":      n_correcciones,
        "palabras_agregadas":  palabras_nuevas,
        "valido":              True,
    }


# ─────────────────────────────────────────────────────────────────────
# MODO STANDALONE
# ─────────────────────────────────────────────────────────────────────

def _modo_standalone():
    import argparse, sys

    parser = argparse.ArgumentParser(
        description="Prueba del preprocesador OCR de BiblioRAPIRO"
    )
    parser.add_argument("--texto", required=True,
                        help="Texto crudo del OCR a preprocesar")
    args = parser.parse_args()

    print("\nBiblioRAPIRO — Preprocesador OCR")
    print("─" * 45)

    resultado = preprocesar_ocr(args.texto, verbose=True)

    print(f"\nTexto original  : {resultado['texto_original']}")
    print(f"Texto final     : {resultado['texto_final']}")
    print(f"Correcciones    : {resultado['n_correcciones']}")
    print(f"Palabras nuevas : {resultado['palabras_agregadas']}")
    print(f"Válido          : {resultado['valido']}")

    if resultado["valido"]:
        print("\n→ Enviando al clasificador...")
        # Importar y clasificar para mostrar el resultado completo
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from clasificador.clasificar import clasificar_texto
        clf = clasificar_texto(resultado["texto_final"])
        print(f"  Categoría   : {clf['categoria']}")
        print(f"  Confianza   : {clf['confianza']:.4f} ({clf['confianza']*100:.1f}%)")
        print(f"  Estado      : {clf['estado'].upper()}")


if __name__ == "__main__":
    _modo_standalone()