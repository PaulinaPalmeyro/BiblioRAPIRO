"""
BiblioRAPIRO — vision/
======================
Módulo de visión artificial del pipeline.
 
Componentes:
    preprocesamiento  → limpieza de regiones detectadas por YOLO
    detector          → wrapper de YOLO (próximo paso)
    ocr               → wrapper de EasyOCR (próximo paso)
"""
 
from .preprocesamiento import preprocesar, recortar_region_yolo
from .ocr import extraer_texto_ocr
from .detector import detectar, detectar_todas

__all__ = [
    "preprocesar", "recortar_region_yolo",
    "extraer_texto_ocr",
    "detectar", "detectar_todas",
]