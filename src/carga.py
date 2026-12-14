"""
Etapa 2: obtención y carga de los datos de la ENDES 2019 (INEI).

Los datos llegan como archivos .zip; cada uno contiene tablas en formato
SPSS (.sav) y sus diccionarios en PDF. Este módulo:
  1. descomprime los .zip de data/raw/ (solo si hace falta) y
  2. lee las tablas .sav que usa el proyecto como DataFrames de pandas.
"""

from pathlib import Path
import zipfile

import pyreadstat

# Carpeta raíz del proyecto (src/ está un nivel por debajo).
RAIZ = Path(__file__).resolve().parent.parent
CARPETA_RAW = RAIZ / "data" / "raw"

# Tablas que usamos: nombre corto -> (zip de origen, ruta del .sav dentro del zip).
# Los nombres y el contenido se verificaron con los diccionarios del INEI.
TABLAS = {
    # Niño: hemoglobina (HC53), edad en meses (HC1), línea de la madre (HC60)
    "rech6": ("691-Modulo74.zip", "Modulo74/RECH6.SAV"),
    # Hogar: región (HV024, Puno = 21), área (HV025), altitud en metros (HV040)
    "rech0": ("691-Modulo64.zip", "Modulo64/RECH0.SAV"),
    # Miembros del hogar: si durmió en la vivienda la noche anterior (HV103)
    "rech1": ("691-Modulo64.zip", "Modulo64/RECH1.sav"),
    # Vivienda: agua, desagüe, piso, combustible, índice de riqueza (HV270)
    "rech23": ("691-Modulo65.zip", "Modulo65/RECH23.SAV"),
    # Mujer en edad fértil (madre): edad (V012) y educación (V106)
    "rec0111": ("691-Modulo66.zip", "Modulo66/REC0111.sav"),
    # Mujer en edad fértil (madre): lengua materna (S119)
    "rec91": ("691-Modulo66.zip", "Modulo66/REC91.sav"),
}


def descomprimir(nombre_zip):
    """Descomprime un .zip de data/raw/ en esa misma carpeta.

    Si los archivos ya existen, no vuelve a descomprimir.
    """
    ruta_zip = CARPETA_RAW / nombre_zip
    with zipfile.ZipFile(ruta_zip) as archivo:
        # Solo extraemos si falta alguno de los archivos del zip.
        faltan = [n for n in archivo.namelist() if not (CARPETA_RAW / n).exists()]
        if faltan:
            archivo.extractall(CARPETA_RAW)


def leer_tabla(nombre, columnas=None):
    """Lee una tabla de la ENDES y devuelve un DataFrame.

    nombre:   clave del diccionario TABLAS (por ejemplo "rech6").
    columnas: lista opcional de columnas a leer (en minúsculas).
              Si es None, se leen todas.

    Los nombres de columna del INEI vienen en MAYÚSCULAS (HC53, HV040...);
    los pasamos a minúsculas para escribir el código de forma uniforme.
    """
    nombre_zip, ruta_sav = TABLAS[nombre]
    descomprimir(nombre_zip)

    # pyreadstat necesita los nombres tal como están en el archivo (mayúsculas).
    usecols = [c.upper() for c in columnas] if columnas else None

    # read_sav devuelve (datos, metadatos); aquí solo usamos los datos.
    # Los metadatos (etiquetas) se consultan con la función etiquetas().
    df, _ = pyreadstat.read_sav(CARPETA_RAW / ruta_sav, usecols=usecols)
    df.columns = df.columns.str.lower()
    return df


def etiquetas(nombre):
    """Devuelve las etiquetas de la tabla: qué significa cada variable
    y qué significa cada código (por ejemplo, HV024 = 21 -> "Puno").

    Sirve para consultar el diccionario sin abrir el PDF.
    """
    nombre_zip, ruta_sav = TABLAS[nombre]
    descomprimir(nombre_zip)
    _, metadata = pyreadstat.read_sav(CARPETA_RAW / ruta_sav, metadataonly=True)
    variables = {k.lower(): v for k, v in metadata.column_names_to_labels.items()}
    valores = {k.lower(): v for k, v in metadata.variable_value_labels.items()}
    return variables, valores


def cargar_todo():
    """Carga las tablas del proyecto y las devuelve en un diccionario."""
    return {nombre: leer_tabla(nombre) for nombre in TABLAS}


if __name__ == "__main__":
    # Prueba rápida: python src/carga.py
    tablas = cargar_todo()
    for nombre, df in tablas.items():
        print(f"{nombre:8s} {df.shape[0]:6d} filas  {df.shape[1]:4d} columnas")
