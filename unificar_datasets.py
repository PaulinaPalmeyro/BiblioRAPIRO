"""
BiblioRAPIRO — Paso 4: Unificación de datasets
================================================
Toma los tres datasets (nuestro, book_cover, book_spine),
remapea las clases al esquema unificado tapa/lomo/dorso,
mezcla todo, hace split 80/20 y genera data.yaml para YOLOv8.

Uso:
    python unificar_datasets.py

Estructura esperada antes de correr:
    BiblioRAPIRO/
    ├── datasets/
    │   ├── nuestro/
    │   │   ├── train/images/ y train/labels/   (o images/ y labels/ directo)
    │   │   └── data.yaml
    │   ├── book_cover/
    │   │   ├── train/  valid/  test/
    │   │   └── data.yaml
    │   └── book_spine/
    │       ├── train/  valid/  test/
    │       └── data.yaml
    └── unificado/   ← se crea solo
"""

import os
import shutil
import random
import yaml
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIGURACIÓN — ajustá estas rutas si es necesario
# ─────────────────────────────────────────────

BASE_DIR    = Path(__file__).parent          # carpeta donde está este script
DATASETS_DIR = BASE_DIR / "datasets"
OUTPUT_DIR  = BASE_DIR / "unificado"

SPLIT_TRAIN = 0.80   # 80% entrenamiento
SPLIT_VAL   = 0.20   # 20% validación
SEED        = 42     # para reproducibilidad del shuffle

# ─────────────────────────────────────────────
# CLASES UNIFICADAS (orden = índice YOLOv8)
# ─────────────────────────────────────────────

CLASES_FINALES = ["tapa", "lomo", "dorso"]
# tapa  → 0
# lomo  → 1
# dorso → 2

# ─────────────────────────────────────────────
# MAPEO DE CLASES POR DATASET
# Clave: nombre de clase en el dataset original
# Valor: nombre de clase unificada
# Cualquier clase que NO esté acá se descarta
# ─────────────────────────────────────────────

MAPEO = {
    # ── Dataset nuestro ──────────────────────
    "tapa":         "tapa",
    "lomo":         "lomo",
    "dorso":        "dorso",

    # ── Book Cover Recognition (turco) ───────
    "on":           "tapa",    # "on"   = frente/tapa
    "sirt":         "lomo",    # "sirt" = lomo/espalda
    "arka":         "dorso",   # "arka" = parte trasera

    # ── Book Spine Detection ──────────────────
    "spine":        "lomo",
    "book_spine":   "lomo",
    "book spine":   "lomo",
    "Book Spine":   "lomo",
    "book":         "tapa",    # algunos datasets llaman "book" a la tapa completa
    "cover":        "tapa",
    "Book Cover":   "tapa",
    "back":         "dorso",
    "back cover":   "dorso",
}

# ─────────────────────────────────────────────
# UTILIDADES
# ─────────────────────────────────────────────

def leer_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def buscar_pares(dataset_path: Path):
    """
    Busca todos los pares (imagen, label) dentro de un dataset,
    sin importar si están en train/, valid/, test/ o directo.
    Devuelve lista de tuplas (path_imagen, path_label).
    """
    pares = []
    extensiones_imagen = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Busca imágenes en todas las subcarpetas
    for img_path in dataset_path.rglob("*"):
        if img_path.suffix.lower() not in extensiones_imagen:
            continue

        # El .txt de anotación está en la carpeta "labels"
        # reemplazando "images" por "labels" en el path
        label_path = Path(str(img_path).replace(
            os.sep + "images" + os.sep,
            os.sep + "labels" + os.sep
        )).with_suffix(".txt")

        if label_path.exists():
            pares.append((img_path, label_path))
        else:
            print(f"  ⚠  Sin label para: {img_path.name} — se omite")

    return pares


def leer_clases_yaml(yaml_path: Path) -> list:
    """
    Lee la lista de clases del data.yaml del dataset.
    Soporta tanto 'names' como lista directa o dict.
    Si los nombres son números ('0', '1'...) los devuelve tal cual;
    el llamador debe usar clases_forzadas en ese caso.
    """
    data = leer_yaml(yaml_path)
    names = data.get("names", [])

    # Roboflow a veces guarda names como dict {0: 'clase', 1: 'clase'}
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys())]

    # Convertir todo a string por si acaso vienen como int
    names = [str(n) for n in names]

    return names


def clases_son_numericas(clases: list) -> bool:
    """Devuelve True si todos los nombres de clase son dígitos ('0', '1', etc.)"""
    return all(c.strip().isdigit() for c in clases)


def remap_label(label_path: Path, clases_origen: list) -> list:
    """
    Lee un archivo .txt de anotaciones YOLOv8,
    remapea los índices de clase al esquema unificado
    y devuelve las líneas ya transformadas.
    Descarta líneas cuya clase no tenga mapeo.
    """
    lineas_out = []

    with open(label_path, "r") as f:
        lineas = f.readlines()

    for linea in lineas:
        linea = linea.strip()
        if not linea:
            continue

        partes = linea.split()
        if len(partes) < 5:
            continue

        idx_original = int(partes[0])

        # Obtener nombre de clase original
        if idx_original >= len(clases_origen):
            print(f"    ⚠  Índice {idx_original} fuera de rango en {label_path.name}")
            continue

        nombre_original = clases_origen[idx_original]

        # Buscar en el mapeo (case-insensitive como fallback)
        nombre_unificado = MAPEO.get(nombre_original)
        if nombre_unificado is None:
            nombre_unificado = MAPEO.get(nombre_original.lower())
        if nombre_unificado is None:
            print(f"    ⚠  Clase '{nombre_original}' sin mapeo — se descarta")
            continue

        # Nuevo índice según clases finales
        nuevo_idx = CLASES_FINALES.index(nombre_unificado)

        # Reconstruir línea con nuevo índice
        nueva_linea = f"{nuevo_idx} " + " ".join(partes[1:])
        lineas_out.append(nueva_linea)

    return lineas_out


# ─────────────────────────────────────────────
# PROCESAMIENTO DE UN DATASET
# ─────────────────────────────────────────────

def procesar_dataset(nombre: str, dataset_path: Path, coleccion: list,
                     clases_forzadas: list = None):
    """
    Lee un dataset completo, remapea las clases y agrega
    los pares (imagen, lineas_label_remapeadas) a la colección.

    clases_forzadas: lista de nombres de clase para usar en vez del data.yaml.
                     Útil cuando el yaml está ausente o sus nombres son incorrectos.
    """
    print(f"\n📂 Procesando dataset: {nombre}")

    if clases_forzadas:
        # Clases inyectadas manualmente, no leemos yaml
        clases_origen = clases_forzadas
        print(f"  Clases forzadas (sin yaml): {clases_origen}")
    else:
        yaml_path = dataset_path / "data.yaml"
        if not yaml_path.exists():
            print(f"  ✗ No se encontró data.yaml en {dataset_path} — se omite")
            return
        clases_origen = leer_clases_yaml(yaml_path)
    print(f"  Clases originales: {clases_origen}")

    pares = buscar_pares(dataset_path)
    print(f"  Pares imagen+label encontrados: {len(pares)}")

    aceptados = 0
    for img_path, label_path in pares:
        lineas_remapeadas = remap_label(label_path, clases_origen)

        if not lineas_remapeadas:
            # Imagen sin anotaciones válidas después del remap
            continue

        coleccion.append({
            "img":    img_path,
            "lineas": lineas_remapeadas,
            "origen": nombre,
        })
        aceptados += 1

    print(f"  ✔ Aceptados: {aceptados} / {len(pares)}")


# ─────────────────────────────────────────────
# ESCRITURA DEL DATASET UNIFICADO
# ─────────────────────────────────────────────

def escribir_split(items: list, split_name: str, output_dir: Path):
    """
    Copia imágenes y escribe labels remapeados en output_dir/train o /valid.
    Renombra archivos para evitar colisiones entre datasets.
    """
    img_dir   = output_dir / split_name / "images"
    label_dir = output_dir / split_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(items):
        # Nombre único: origen_índice_nombreoriginal
        ext         = item["img"].suffix.lower()
        base_nombre = f"{item['origen']}_{i:05d}{ext}"
        label_nombre = f"{item['origen']}_{i:05d}.txt"

        # Copiar imagen
        shutil.copy2(item["img"], img_dir / base_nombre)

        # Escribir label remapeado
        with open(label_dir / label_nombre, "w") as f:
            f.write("\n".join(item["lineas"]))

    return len(items)


def generar_yaml(output_dir: Path):
    """Genera el data.yaml final para YOLOv8."""
    contenido = {
        "path":  str(output_dir.resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "nc":    len(CLASES_FINALES),
        "names": CLASES_FINALES,
    }
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(contenido, f, default_flow_style=False, allow_unicode=True)
    print(f"\n✔ data.yaml generado en: {yaml_path}")


# ─────────────────────────────────────────────
# RESUMEN FINAL
# ─────────────────────────────────────────────

def imprimir_resumen(coleccion: list, train: list, val: list):
    print("\n" + "═" * 50)
    print("RESUMEN DE UNIFICACIÓN")
    print("═" * 50)

    # Por origen
    origenes = {}
    for item in coleccion:
        origenes[item["origen"]] = origenes.get(item["origen"], 0) + 1
    for origen, cantidad in origenes.items():
        print(f"  {origen:20s}: {cantidad} imágenes")

    print(f"\n  TOTAL combinado  : {len(coleccion)}")
    print(f"  → Train (80%)    : {len(train)}")
    print(f"  → Val   (20%)    : {len(val)}")

    # Por clase
    print("\n  Distribución por clase:")
    conteo = {c: 0 for c in CLASES_FINALES}
    for item in coleccion:
        for linea in item["lineas"]:
            idx = int(linea.split()[0])
            conteo[CLASES_FINALES[idx]] += 1
    for clase, n in conteo.items():
        print(f"    {clase:10s}: {n} anotaciones")

    print("═" * 50)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════╗")
    print("║  BiblioRAPIRO — Unificación de Datasets  ║")
    print("╚══════════════════════════════════════════╝")

    # 1. Limpiar output si ya existe
    if OUTPUT_DIR.exists():
        print(f"\n⚠  La carpeta '{OUTPUT_DIR}' ya existe. Se va a reemplazar.")
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    # 2. Procesar cada dataset
    coleccion = []

    # ── Dataset nuestro ───────────────────────────────────────────────────────
    # No tiene data.yaml. Las clases son tapa/lomo/dorso que pusimos nosotros
    # en el script de captura. Los índices en los .txt son 0=tapa, 1=lomo, 2=dorso.
    procesar_dataset(
        "nuestro",
        DATASETS_DIR / "nuestro",
        coleccion,
        clases_forzadas=["tapa", "lomo", "dorso"],
    )

    # ── Book Cover Recognition ─────────────────────────────────────────────────
    # Tiene data.yaml correcto con nombres en turco (on/sirt/arka). Se lee solo.
    procesar_dataset(
        "book_cover",
        DATASETS_DIR / "book_cover",
        coleccion,
    )

    # ── Book Spine Detection ───────────────────────────────────────────────────
    # Su data.yaml tiene names: ['0'] — nombre numérico inútil.
    # nc: 1 → una sola clase → todos los lomos. Forzamos el nombre real.
    procesar_dataset(
        "book_spine",
        DATASETS_DIR / "book_spine",
        coleccion,
        clases_forzadas=["lomo"],   # índice 0 = lomo
    )

    if not coleccion:
        print("\n✗ No se encontraron imágenes válidas. Verificá las rutas.")
        return

    # 3. Shuffle y split
    random.seed(SEED)
    random.shuffle(coleccion)

    corte      = int(len(coleccion) * SPLIT_TRAIN)
    train_items = coleccion[:corte]
    val_items   = coleccion[corte:]

    # 4. Escribir splits
    print(f"\n📁 Escribiendo dataset unificado en: {OUTPUT_DIR}")
    n_train = escribir_split(train_items, "train", OUTPUT_DIR)
    n_val   = escribir_split(val_items,   "valid", OUTPUT_DIR)
    print(f"  ✔ Train: {n_train} imágenes")
    print(f"  ✔ Val:   {n_val} imágenes")

    # 5. Generar data.yaml
    generar_yaml(OUTPUT_DIR)

    # 6. Resumen
    imprimir_resumen(coleccion, train_items, val_items)

    print(f"\n✅ Listo. Podés subir la carpeta '{OUTPUT_DIR.name}' a Google Drive.")


if __name__ == "__main__":
    main()