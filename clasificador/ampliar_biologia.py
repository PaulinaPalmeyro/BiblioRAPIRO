"""
BiblioRAPIRO — clasificador/ampliar_biologia.py
================================================
Amplía la categoría "Biología y Medio Ambiente" en el dataset existente.
Busca libros nuevos y los agrega al CSV/JSON sin tocar las otras categorías.

Uso:
    python clasificador/ampliar_biologia.py

Requiere:
    - clasificador/.env con GOOGLE_BOOKS_API_KEY
    - clasificador/dataset/dataset_biblirapiro.csv existente
"""

import os
import csv
import json
import time
import re
import requests
from pathlib import Path
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────

BASE_DIR     = Path(__file__).parent
DATASET_DIR  = BASE_DIR / "dataset"
CSV_PATH     = DATASET_DIR / "dataset_biblirapiro.csv"
JSON_PATH    = DATASET_DIR / "dataset_biblirapiro.json"

OBJETIVO_BIOLOGIA = 150   # cuántos registros queremos tener al final
CATEGORIA_TARGET  = "Biología y Medio Ambiente"

# Términos adicionales más específicos para conseguir más variedad
TERMINOS_EXTRA = [
    "biología celular molecular español",
    "ecología ecosistemas latinoamérica",
    "genética evolución universidad",
    "microbiología clínica bacterias",
    "botánica taxonomía plantas",
    "zoología vertebrados invertebrados",
    "biotecnología aplicada",
    "ciencias ambientales contaminación",
    "bioquímica metabolismo",
    "biología marina oceánica",
    "parasitología epidemiología",
    "fisiología vegetal",
    "genómica proteómica bioinformática",
    "conservación biodiversidad",
]

PALABRAS_CLAVE = [
    "biología", "célula", "genética", "adn", "evolución", "ecología",
    "ecosistema", "medio ambiente", "microbiología", "bacteria",
    "virus", "planta", "animal", "biotecnología", "especie",
    "sustentabilidad", "biodiversidad", "organismo", "proteína",
    "enzima", "metabolismo", "fotosíntesis", "zoología", "botánica",
]


# ─────────────────────────────────────────────────────────────────────
# UTILIDADES (copiadas del script original para ser autónomo)
# ─────────────────────────────────────────────────────────────────────

def cargar_env():
    ruta = BASE_DIR / ".env"
    if not ruta.exists():
        return
    with open(str(ruta), encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith("#") or "=" not in linea:
                continue
            clave, _, valor = linea.partition("=")
            clave = clave.strip()
            valor = valor.strip().strip('"').strip("'")
            if clave and clave not in os.environ:
                os.environ[clave] = valor


def normalizar_texto(texto):
    if not texto:
        return ""
    texto = re.sub(r'\s+', ' ', texto.strip())
    texto = texto.replace('"', "'")
    return texto[:500]


def buscar_google_books(query, api_key, max_resultados=40):
    url    = "https://www.googleapis.com/books/v1/volumes"
    libros = []
    params = {
        "q":           query,
        "langRestrict": "es",
        "maxResults":  max_resultados,
        "startIndex":  0,
        "printType":   "books",
        "key":         api_key,
    }
    try:
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            print(f"    HTTP {r.status_code} para '{query}'")
            return libros

        for item in r.json().get("items", []):
            info   = item.get("volumeInfo", {})
            titulo = info.get("title", "")
            if not titulo:
                continue

            subtitulo     = info.get("subtitle", "")
            titulo_completo = f"{titulo}: {subtitulo}" if subtitulo else titulo
            autores       = ", ".join(info.get("authors", []))
            descripcion   = normalizar_texto(info.get("description", ""))
            isbn_list     = info.get("industryIdentifiers", [])
            isbn          = next(
                (x["identifier"] for x in isbn_list if x.get("type") == "ISBN_13"), ""
            ) or (isbn_list[0]["identifier"] if isbn_list else "")
            anio          = info.get("publishedDate", "")[:4]
            editorial     = info.get("publisher", "")
            categorias_g  = info.get("categories", [])
            paginas       = info.get("pageCount", "")
            idioma        = info.get("language", "")

            libros.append({
                "titulo":            normalizar_texto(titulo_completo),
                "autores":           normalizar_texto(autores),
                "descripcion":       descripcion,
                "isbn":              isbn,
                "anio":              anio,
                "editorial":         normalizar_texto(editorial),
                "paginas":           paginas,
                "idioma":            idioma,
                "categorias_fuente": " | ".join(categorias_g),
                "fuente":            "google_books",
            })
    except Exception as e:
        print(f"    Error: {e}")
    return libros


def buscar_open_library(query, max_resultados=20):
    url    = "https://openlibrary.org/search.json"
    libros = []
    params = {
        "q":       query,
        "language": "spa",
        "limit":   max_resultados,
        "fields":  "title,author_name,subject,isbn,first_publish_year,publisher",
    }
    try:
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            return libros
        for doc in r.json().get("docs", []):
            titulo = doc.get("title", "")
            if not titulo:
                continue
            libros.append({
                "titulo":            normalizar_texto(titulo),
                "autores":           normalizar_texto(", ".join(doc.get("author_name", [])[:3])),
                "descripcion":       "",
                "isbn":              (doc.get("isbn") or [""])[0],
                "anio":              str(doc.get("first_publish_year", "")),
                "editorial":         ", ".join(doc.get("publisher", [])[:2]),
                "paginas":           "",
                "idioma":            "es",
                "categorias_fuente": " | ".join(doc.get("subject", [])[:5]),
                "fuente":            "open_library",
            })
    except Exception as e:
        print(f"    Error OL: {e}")
    return libros


def tiene_palabras_clave_biologia(titulo, descripcion):
    """Verifica que el libro realmente habla de biología."""
    texto = f"{titulo} {descripcion}".lower()
    return any(kw in texto for kw in PALABRAS_CLAVE)


def construir_texto_clasificacion(libro):
    partes = []
    if libro["titulo"]:
        partes.append(libro["titulo"])
    if libro["autores"]:
        partes.append(libro["autores"])
    if libro["descripcion"]:
        partes.append(libro["descripcion"][:200])
    return " | ".join(partes)


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

def main():
    cargar_env()
    api_key = os.environ.get("GOOGLE_BOOKS_API_KEY")
    if not api_key:
        print("❌ No se encontró GOOGLE_BOOKS_API_KEY en .env")
        return

    print("═" * 55)
    print("BiblioRAPIRO — Ampliación: Biología y Medio Ambiente")
    print("═" * 55)

    # ── Cargar dataset existente ──────────────────────────────────────
    print(f"\n[1/4] Cargando dataset existente desde {CSV_PATH}...")
    registros_existentes = []
    titulos_vistos = set()

    with open(str(CSV_PATH), encoding="utf-8") as f:
        reader = csv.DictReader(f)
        campos = reader.fieldnames
        for row in reader:
            registros_existentes.append(row)
            titulos_vistos.add(row["titulo"].lower().strip())

    n_biologia_actual = sum(
        1 for r in registros_existentes if r["categoria"] == CATEGORIA_TARGET
    )
    print(f"      Total registros       : {len(registros_existentes)}")
    print(f"      Biología actuales     : {n_biologia_actual}")
    print(f"      Objetivo              : {OBJETIVO_BIOLOGIA}")
    print(f"      Necesitamos agregar   : {max(0, OBJETIVO_BIOLOGIA - n_biologia_actual)}")

    if n_biologia_actual >= OBJETIVO_BIOLOGIA:
        print(f"\n✅ Ya tenés {n_biologia_actual} registros — no hace falta ampliar")
        return

    # ── Buscar libros nuevos ──────────────────────────────────────────
    print(f"\n[2/4] Buscando libros nuevos de Biología...")
    candidatos = []

    for i, termino in enumerate(TERMINOS_EXTRA):
        print(f"      [{i+1:2d}/{len(TERMINOS_EXTRA)}] '{termino}'...")

        lote_g = buscar_google_books(termino, api_key, max_resultados=40)
        candidatos.extend(lote_g)
        time.sleep(0.5)

        lote_ol = buscar_open_library(termino, max_resultados=20)
        candidatos.extend(lote_ol)
        time.sleep(0.3)

        if len(candidatos) > 800:
            break

    print(f"\n      Candidatos encontrados : {len(candidatos)}")

    # ── Filtrar y construir nuevos registros ──────────────────────────
    print(f"\n[3/4] Filtrando duplicados y verificando pertinencia...")
    nuevos_registros = []

    for libro in candidatos:
        titulo_norm = libro["titulo"].lower().strip()

        # Saltar si ya está en el dataset
        if titulo_norm in titulos_vistos or len(titulo_norm) < 5:
            continue

        # Verificar que realmente habla de biología
        if not tiene_palabras_clave_biologia(libro["titulo"], libro["descripcion"]):
            continue

        # Filtro de calidad: necesita descripción o categoría de fuente útil
        tiene_descripcion  = bool(libro["descripcion"].strip())
        tiene_cat_fuente   = "biol" in libro["categorias_fuente"].lower() or \
                             "natur" in libro["categorias_fuente"].lower() or \
                             "ecolog" in libro["categorias_fuente"].lower() or \
                             "science" in libro["categorias_fuente"].lower()

        if not tiene_descripcion and not tiene_cat_fuente:
            continue

        # Determinar método y confianza
        if tiene_cat_fuente:
            metodo     = "mapeo_fuente"
            confianza  = 0.85
        elif tiene_descripcion:
            metodo     = "palabras_clave"
            confianza  = 0.75
        else:
            metodo     = "busqueda_original"
            confianza  = 0.60

        titulos_vistos.add(titulo_norm)
        nuevos_registros.append({
            "titulo":                    libro["titulo"],
            "autores":                   libro["autores"],
            "descripcion":               libro["descripcion"],
            "isbn":                      libro["isbn"],
            "anio":                      libro["anio"],
            "editorial":                 libro["editorial"],
            "paginas":                   libro["paginas"],
            "idioma":                    libro["idioma"],
            "categoria":                 CATEGORIA_TARGET,
            "confianza_categoria":       confianza,
            "metodo_asignacion":         metodo,
            "categorias_fuente_original": libro["categorias_fuente"],
            "fuente":                    libro["fuente"],
            "texto_para_clasificar":     construir_texto_clasificacion(libro),
        })

        # Parar cuando tengamos suficientes
        if n_biologia_actual + len(nuevos_registros) >= OBJETIVO_BIOLOGIA:
            break

    print(f"      Nuevos registros válidos: {len(nuevos_registros)}")

    # ── Guardar dataset ampliado ──────────────────────────────────────
    print(f"\n[4/4] Guardando dataset ampliado...")

    todos = registros_existentes + nuevos_registros

    # CSV
    with open(str(CSV_PATH), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(todos)

    # JSON
    with open(str(JSON_PATH), "w", encoding="utf-8") as f:
        json.dump(todos, f, ensure_ascii=False, indent=2)

    # Resumen
    n_biologia_final = sum(1 for r in todos if r["categoria"] == CATEGORIA_TARGET)
    print(f"\n      Dataset anterior : {len(registros_existentes)} registros")
    print(f"      Registros nuevos : {len(nuevos_registros)}")
    print(f"      Dataset final    : {len(todos)} registros")
    print(f"      Biología final   : {n_biologia_final}")
    print(f"\n✅ Dataset guardado en {CSV_PATH}")
    print("   Podés reentrenar la red ahora con: python clasificador/entrenar_clasificador.py")


if __name__ == "__main__":
    main()