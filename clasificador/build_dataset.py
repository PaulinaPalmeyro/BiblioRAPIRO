#!/usr/bin/env python3
"""
BiblioRAPIRO - Generador de Dataset de Libros Universitarios en Español
========================================================================
Fuentes:
  1. Google Books API  (búsqueda por términos académicos en español)
  2. Open Library API  (búsqueda complementaria, sin límite de clave)

Salida:
  dataset_biblirapiro.csv   — dataset principal listo para IA
  dataset_biblirapiro.json  — misma data en JSON
  resumen_categorias.txt    — estadísticas por categoría

Uso:
  python build_dataset.py
  python build_dataset.py --max-por-categoria 150

  La clave de Google Books se lee de la variable de entorno GOOGLE_BOOKS_API_KEY
  o del archivo .env en el directorio del script (ver .env.example).
"""

import requests
import json
import csv
import time
import re
import argparse
import os
from collections import defaultdict

ENV_API_KEY = "GOOGLE_BOOKS_API_KEY"


def cargar_env(archivo=".env"):
    """Carga variables desde un archivo .env sin sobrescribir las ya definidas."""
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), archivo)
    if not os.path.isfile(ruta):
        return
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith("#") or "=" not in linea:
                continue
            clave, _, valor = linea.partition("=")
            clave = clave.strip()
            valor = valor.strip().strip('"').strip("'")
            if clave and clave not in os.environ:
                os.environ[clave] = valor


def obtener_api_key(cli_key=None):
    """Resuelve la API key: argumento CLI > variable de entorno."""
    return cli_key or os.environ.get(ENV_API_KEY)


# ─────────────────────────────────────────────────────────────────────────────
# CATEGORÍAS UNIVERSITARIAS Y SUS TÉRMINOS DE BÚSQUEDA
# Cada categoría tiene: términos en español para buscar + palabras clave
# que refuerzan la clasificación cuando aparecen en título/descripción
# ─────────────────────────────────────────────────────────────────────────────
CATEGORIAS = {
    "Informática e Ingeniería en Sistemas": {
        "terminos_busqueda": [
            "programación python", "algoritmos estructuras datos",
            "bases de datos sql", "redes computadoras", "sistemas operativos",
            "ingeniería software", "inteligencia artificial machine learning",
            "desarrollo web javascript", "arquitectura computadoras",
            "seguridad informática", "programación orientada objetos java",
            "compiladores lenguajes programación",
        ],
        "palabras_clave": [
            "programación", "algoritmo", "software", "hardware", "código",
            "base de datos", "red", "sistema operativo", "compilador",
            "python", "java", "javascript", "c++", "sql", "api",
            "inteligencia artificial", "machine learning", "deep learning",
            "ciberseguridad", "nube", "microservicio", "devops",
        ],
    },
    "Administración y Ciencias Económicas": {
        "terminos_busqueda": [
            "administración empresas gestión", "contabilidad costos",
            "marketing estrategia comercial", "finanzas corporativas",
            "recursos humanos organizaciones", "economía microeconomía",
            "gestión proyectos empresariales", "logística cadena suministro",
            "liderazgo management", "emprendimiento negocios",
        ],
        "palabras_clave": [
            "administración", "gestión", "empresa", "organización", "marketing",
            "finanzas", "contabilidad", "balance", "presupuesto", "costo",
            "economía", "mercado", "estrategia", "liderazgo", "recursos humanos",
            "logística", "emprendimiento", "negocio", "gerencia", "inversión",
        ],
    },
    "Derecho": {
        "terminos_busqueda": [
            "derecho civil contratos", "derecho penal procesal",
            "derecho constitucional argentino", "derecho comercial societario",
            "derecho laboral trabajo", "derecho administrativo público",
            "derecho internacional privado", "derecho tributario fiscal",
        ],
        "palabras_clave": [
            "derecho", "ley", "código civil", "código penal", "contrato",
            "obligación", "responsabilidad", "juicio", "proceso judicial",
            "constitución", "normativa", "legislación", "jurisprudencia",
            "abogado", "tribunal", "delito", "sentencia", "demanda",
        ],
    },
    "Medicina y Ciencias de la Salud": {
        "terminos_busqueda": [
            "anatomía humana fisiología", "farmacología medicamentos",
            "patología enfermedades", "cirugía técnicas quirúrgicas",
            "pediatría neonatología", "psiquiatría salud mental",
            "enfermería cuidados", "bioquímica clínica laboratorio",
            "nutrición dietética", "cardiología diagnóstico",
        ],
        "palabras_clave": [
            "medicina", "salud", "enfermedad", "diagnóstico", "tratamiento",
            "anatomía", "fisiología", "farmacología", "cirugía", "clínica",
            "paciente", "hospital", "síntoma", "patología", "terapia",
            "enfermería", "nutrición", "bioquímica", "inmunología",
        ],
    },
    "Ingeniería Civil y Arquitectura": {
        "terminos_busqueda": [
            "estructuras hormigón armado", "hidráulica obras civiles",
            "topografía geodesia", "diseño arquitectónico urbanismo",
            "resistencia materiales mecánica", "instalaciones edilicias",
            "geotecnia suelos fundaciones", "proyecto arquitectura",
        ],
        "palabras_clave": [
            "estructura", "hormigón", "acero", "cálculo estructural",
            "hidráulica", "topografía", "urbanismo", "plano", "construcción",
            "arquitectura", "diseño", "suelo", "fundación", "instalación",
            "resistencia", "puente", "edificio",
        ],
    },
    "Psicología y Ciencias Sociales": {
        "terminos_busqueda": [
            "psicología cognitiva conductual", "psicoanálisis freud lacan",
            "sociología teoría social", "trabajo social intervención",
            "psicología educativa aprendizaje", "psicología organizacional",
            "neuropsicología desarrollo", "métodos investigación social",
        ],
        "palabras_clave": [
            "psicología", "conducta", "mente", "emoción", "cognición",
            "inconsciente", "terapia psicológica", "sociología", "sociedad",
            "cultura", "trabajo social", "comunidad", "desarrollo humano",
            "personalidad", "aprendizaje", "motivación", "percepción",
        ],
    },
    "Matemática y Estadística": {
        "terminos_busqueda": [
            "cálculo diferencial integral", "álgebra lineal matrices",
            "probabilidad estadística inferencia", "matemática discreta",
            "análisis matemático real", "ecuaciones diferenciales",
            "estadística aplicada investigación", "optimización matemática",
        ],
        "palabras_clave": [
            "cálculo", "álgebra", "estadística", "probabilidad", "función",
            "derivada", "integral", "matriz", "vector", "conjunto",
            "ecuación", "teorema", "demostración", "distribución", "variable",
            "regresión", "hipótesis", "inferencia",
        ],
    },
    "Física y Química": {
        "terminos_busqueda": [
            "física mecánica clásica", "electromagnetismo óptica",
            "química orgánica reacciones", "química inorgánica analítica",
            "termodinámica estadística", "física cuántica moderna",
            "fisicoquímica equilibrio", "espectroscopía laboratorio",
        ],
        "palabras_clave": [
            "física", "mecánica", "electromagnetismo", "óptica", "quantum",
            "química", "orgánica", "inorgánica", "reacción", "molécula",
            "átomo", "energía", "fuerza", "campo", "termodinámica",
            "espectro", "laboratorio", "experimento",
        ],
    },
    "Literatura y Humanidades": {
        "terminos_busqueda": [
            "literatura hispanoamericana novela", "literatura argentina",
            "lingüística gramática española", "filosofía pensamiento",
            "historia argentina latinoamérica", "teoría literaria crítica",
            "comunicación periodismo", "arte cultura estética",
        ],
        "palabras_clave": [
            "literatura", "novela", "poesía", "cuento", "autor", "obra",
            "narrativa", "lingüística", "gramática", "idioma", "filosofía",
            "historia", "cultura", "arte", "comunicación", "periodismo",
            "crítica", "teoría", "humanidades",
        ],
    },
    "Biología y Medio Ambiente": {
        "terminos_busqueda": [
            "biología celular molecular", "ecología medio ambiente",
            "genética evolución", "microbiología bacterias virus",
            "botánica plantas zoología", "biotecnología genómica",
            "ciencias ambientales sustentabilidad",
        ],
        "palabras_clave": [
            "biología", "célula", "genética", "ADN", "evolución", "ecología",
            "ecosistema", "medio ambiente", "microbiología", "bacteria",
            "virus", "planta", "animal", "biotecnología", "especie",
            "sustentabilidad", "biodiversidad",
        ],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# MAPEO DE CATEGORÍAS DE GOOGLE BOOKS → CATEGORÍAS PROPIAS
# ─────────────────────────────────────────────────────────────────────────────
MAPA_GOOGLE_A_PROPIO = {
    # Informática
    "computers": "Informática e Ingeniería en Sistemas",
    "technology": "Informática e Ingeniería en Sistemas",
    "science / computer": "Informática e Ingeniería en Sistemas",
    "mathematics / computer science": "Informática e Ingeniería en Sistemas",
    # Administración
    "business & economics": "Administración y Ciencias Económicas",
    "business": "Administración y Ciencias Económicas",
    "economics": "Administración y Ciencias Económicas",
    "management": "Administración y Ciencias Económicas",
    # Derecho
    "law": "Derecho",
    "political science": "Derecho",
    # Medicina
    "medical": "Medicina y Ciencias de la Salud",
    "health & fitness": "Medicina y Ciencias de la Salud",
    "psychology": "Psicología y Ciencias Sociales",
    # Matemática
    "mathematics": "Matemática y Estadística",
    "math": "Matemática y Estadística",
    # Ciencias
    "science": "Física y Química",
    "science / physics": "Física y Química",
    "science / chemistry": "Física y Química",
    "science / biology": "Biología y Medio Ambiente",
    "nature": "Biología y Medio Ambiente",
    # Humanidades
    "literary criticism": "Literatura y Humanidades",
    "fiction": "Literatura y Humanidades",
    "language arts & disciplines": "Literatura y Humanidades",
    "history": "Literatura y Humanidades",
    "philosophy": "Literatura y Humanidades",
    # Ingeniería
    "architecture": "Ingeniería Civil y Arquitectura",
    "technology & engineering": "Informática e Ingeniería en Sistemas",
}


def normalizar_texto(texto):
    """Limpia y normaliza un texto para el dataset."""
    if not texto:
        return ""
    texto = re.sub(r'\s+', ' ', texto.strip())
    texto = texto.replace('"', "'")
    return texto[:500]  # límite razonable para descripciones


def inferir_categoria_por_palabras_clave(titulo, descripcion, autor=""):
    """
    Infiere la categoría más probable analizando palabras clave
    en el título y descripción. Devuelve (categoría, confianza 0-1).
    """
    texto = f"{titulo} {descripcion} {autor}".lower()
    puntuaciones = {}

    for categoria, datos in CATEGORIAS.items():
        puntos = 0
        for kw in datos["palabras_clave"]:
            if kw.lower() in texto:
                # título vale más que descripción
                puntos += 3 if kw.lower() in titulo.lower() else 1
        puntuaciones[categoria] = puntos

    mejor = max(puntuaciones, key=puntuaciones.get)
    total = sum(puntuaciones.values()) or 1
    confianza = round(puntuaciones[mejor] / total, 3)

    if puntuaciones[mejor] == 0:
        return None, 0.0
    return mejor, confianza


def mapear_categoria_google(categorias_google):
    """Intenta mapear las categorías de Google Books a las propias."""
    if not categorias_google:
        return None
    for cat in categorias_google:
        cat_lower = cat.lower()
        for clave, valor in MAPA_GOOGLE_A_PROPIO.items():
            if clave in cat_lower:
                return valor
    return None


def buscar_google_books(query, api_key=None, max_resultados=40, lang="es"):
    """Busca libros en Google Books API."""
    url = "https://www.googleapis.com/books/v1/volumes"
    libros = []
    start_index = 0
    max_resultados = min(max_resultados, 40)  # API limita a 40 por llamada

    params = {
        "q": query,
        "langRestrict": lang,
        "maxResults": max_resultados,
        "startIndex": start_index,
        "printType": "books",
    }
    if api_key:
        params["key"] = api_key

    try:
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            return libros

        data = r.json()
        items = data.get("items", [])

        for item in items:
            info = item.get("volumeInfo", {})
            titulo = info.get("title", "")
            if not titulo:
                continue

            subtitulo = info.get("subtitle", "")
            titulo_completo = f"{titulo}: {subtitulo}" if subtitulo else titulo

            autores = ", ".join(info.get("authors", []))
            descripcion = normalizar_texto(info.get("description", ""))
            isbn_list = info.get("industryIdentifiers", [])
            isbn = ""
            for id_entry in isbn_list:
                if id_entry.get("type") == "ISBN_13":
                    isbn = id_entry.get("identifier", "")
                    break
            if not isbn:
                for id_entry in isbn_list:
                    isbn = id_entry.get("identifier", "")
                    break

            anio = info.get("publishedDate", "")[:4] if info.get("publishedDate") else ""
            editorial = info.get("publisher", "")
            categorias_google = info.get("categories", [])
            paginas = info.get("pageCount", "")
            idioma = info.get("language", "")

            libros.append({
                "titulo": normalizar_texto(titulo_completo),
                "autores": normalizar_texto(autores),
                "descripcion": descripcion,
                "isbn": isbn,
                "anio": anio,
                "editorial": normalizar_texto(editorial),
                "paginas": paginas,
                "idioma": idioma,
                "categorias_fuente": " | ".join(categorias_google),
                "fuente": "google_books",
            })
    except Exception as e:
        print(f"    [!] Error Google Books: {e}")

    return libros


def buscar_open_library(query, max_resultados=20):
    """Busca libros en Open Library API (sin clave requerida)."""
    url = "https://openlibrary.org/search.json"
    libros = []

    params = {
        "q": query,
        "language": "spa",
        "limit": max_resultados,
        "fields": "title,author_name,subject,isbn,first_publish_year,publisher,number_of_pages_median",
    }

    try:
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            return libros

        data = r.json()
        docs = data.get("docs", [])

        for doc in docs:
            titulo = doc.get("title", "")
            if not titulo:
                continue

            autores = ", ".join(doc.get("author_name", [])[:3])
            isbn_list = doc.get("isbn", [])
            isbn = isbn_list[0] if isbn_list else ""
            anio = str(doc.get("first_publish_year", ""))
            editorial = ", ".join(doc.get("publisher", [])[:2])
            paginas = doc.get("number_of_pages_median", "")
            subjects = doc.get("subject", [])
            descripcion = ""  # Open Library no da descripción en search

            libros.append({
                "titulo": normalizar_texto(titulo),
                "autores": normalizar_texto(autores),
                "descripcion": descripcion,
                "isbn": isbn,
                "anio": anio,
                "editorial": normalizar_texto(editorial),
                "paginas": paginas,
                "idioma": "es",
                "categorias_fuente": " | ".join(subjects[:5]),
                "fuente": "open_library",
            })
    except Exception as e:
        print(f"    [!] Error Open Library: {e}")

    return libros


def asignar_categoria_final(libro, categoria_busqueda):
    """
    Determina la categoría final del libro usando:
    1. Mapeo de categorías de la fuente (Google Books)
    2. Análisis de palabras clave en título/descripción
    3. Categoría de la búsqueda original como fallback
    Devuelve (categoría, método, confianza).
    """
    # Intento 1: Mapeo directo desde categorías de la fuente
    cat_mapeada = mapear_categoria_google(
        libro["categorias_fuente"].split(" | ") if libro["categorias_fuente"] else []
    )
    if cat_mapeada:
        return cat_mapeada, "mapeo_fuente", 0.85

    # Intento 2: Palabras clave en título + descripción
    cat_kw, confianza = inferir_categoria_por_palabras_clave(
        libro["titulo"], libro["descripcion"], libro["autores"]
    )
    if cat_kw and confianza >= 0.25:
        return cat_kw, "palabras_clave", confianza

    # Fallback: usar la categoría del término de búsqueda
    return categoria_busqueda, "busqueda_original", 0.5


def construir_texto_clasificacion(libro):
    """
    Genera el campo 'texto_para_clasificar' que la IA usará como entrada.
    Es lo que el OCR del robot va a extraer de la tapa/lomo del libro.
    """
    partes = []
    if libro["titulo"]:
        partes.append(libro["titulo"])
    if libro["autores"]:
        partes.append(libro["autores"])
    if libro["descripcion"]:
        # Solo las primeras 200 chars de descripción para simular OCR parcial
        partes.append(libro["descripcion"][:200])
    return " | ".join(partes)


def generar_dataset(api_key=None, max_por_categoria=80, output_dir="."):
    """Función principal: genera el dataset completo."""
    print("=" * 65)
    print("  BiblioRAPIRO — Generador de Dataset")
    print("=" * 65)

    if not api_key:
        print(
            f"\n  [!] Sin {ENV_API_KEY}: cuota limitada a ~100 req/día en Google Books."
            f"\n      Copiá .env.example a .env y agregá tu clave para más cuota.\n"
        )

    todos_los_libros = []
    vistos = set()  # para evitar duplicados por título
    stats = defaultdict(int)

    for categoria, datos in CATEGORIAS.items():
        print(f"\n📚 Categoría: {categoria}")
        libros_categoria = []
        terminos = datos["terminos_busqueda"]

        for i, termino in enumerate(terminos):
            if len(libros_categoria) >= max_por_categoria:
                break

            print(f"   [{i+1}/{len(terminos)}] Buscando: '{termino}'...")

            # Google Books
            lote = buscar_google_books(termino, api_key=api_key, max_resultados=20)
            libros_categoria.extend(lote)
            time.sleep(0.5)  # respetar rate limit

            # Open Library (complementario)
            if len(libros_categoria) < max_por_categoria // 2:
                lote_ol = buscar_open_library(termino, max_resultados=10)
                libros_categoria.extend(lote_ol)
                time.sleep(0.3)

        # Procesar, desduplicar y asignar categoría
        agregados = 0
        for libro in libros_categoria:
            titulo_norm = libro["titulo"].lower().strip()
            if titulo_norm in vistos or len(titulo_norm) < 3:
                continue
            if agregados >= max_por_categoria:
                break

            cat_final, metodo, confianza = asignar_categoria_final(libro, categoria)

            # Filtro de calidad: descartar si confianza muy baja y no hay descripción
            if confianza < 0.3 and not libro["descripcion"]:
                continue

            vistos.add(titulo_norm)
            registro = {
                "titulo": libro["titulo"],
                "autores": libro["autores"],
                "descripcion": libro["descripcion"],
                "isbn": libro["isbn"],
                "anio": libro["anio"],
                "editorial": libro["editorial"],
                "paginas": libro["paginas"],
                "idioma": libro["idioma"],
                "categoria": cat_final,
                "confianza_categoria": confianza,
                "metodo_asignacion": metodo,
                "categorias_fuente_original": libro["categorias_fuente"],
                "fuente": libro["fuente"],
                "texto_para_clasificar": construir_texto_clasificacion(libro),
            }
            todos_los_libros.append(registro)
            stats[cat_final] += 1
            agregados += 1

        print(f"   ✓ {agregados} libros únicos agregados para esta categoría")

    # ── Guardar CSV ──────────────────────────────────────────────────────────
    csv_path = os.path.join(output_dir, "dataset_biblirapiro.csv")
    campos = [
        "titulo", "autores", "descripcion", "isbn", "anio", "editorial",
        "paginas", "idioma", "categoria", "confianza_categoria",
        "metodo_asignacion", "categorias_fuente_original", "fuente",
        "texto_para_clasificar",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(todos_los_libros)

    # ── Guardar JSON ─────────────────────────────────────────────────────────
    json_path = os.path.join(output_dir, "dataset_biblirapiro.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(todos_los_libros, f, ensure_ascii=False, indent=2)

    # ── Guardar resumen ──────────────────────────────────────────────────────
    resumen_path = os.path.join(output_dir, "resumen_categorias.txt")
    with open(resumen_path, "w", encoding="utf-8") as f:
        f.write("BiblioRAPIRO — Resumen del Dataset\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total de libros: {len(todos_los_libros)}\n\n")
        f.write("Distribución por categoría:\n")
        for cat, n in sorted(stats.items(), key=lambda x: -x[1]):
            barra = "█" * (n // 3)
            f.write(f"  {cat[:45]:<45} {n:>4} {barra}\n")
        f.write("\nMétodos de asignación de categoría:\n")
        metodos = defaultdict(int)
        for libro in todos_los_libros:
            metodos[libro["metodo_asignacion"]] += 1
        for m, n in metodos.items():
            f.write(f"  {m:<25} {n}\n")

    # ── Resumen en consola ───────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  Dataset generado: {len(todos_los_libros)} libros")
    print(f"  CSV  → {csv_path}")
    print(f"  JSON → {json_path}")
    print(f"  Info → {resumen_path}")
    print("\n  Distribución por categoría:")
    for cat, n in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"    {cat[:50]:<50} {n}")
    print("=" * 65)

    return todos_los_libros


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cargar_env()

    parser = argparse.ArgumentParser(
        description="Generador de dataset de libros universitarios para BiblioRAPIRO"
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=(
            f"Sobrescribe la clave de Google Books (por defecto se usa {ENV_API_KEY} "
            "desde el entorno o .env)"
        ),
    )
    parser.add_argument(
        "--max-por-categoria",
        type=int,
        default=80,
        help="Máximo de libros por categoría (default: 80)"
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directorio de salida (default: directorio actual)"
    )
    args = parser.parse_args()

    generar_dataset(
        api_key=obtener_api_key(args.api_key),
        max_por_categoria=args.max_por_categoria,
        output_dir=args.output_dir,
    )
