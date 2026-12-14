"""
Etapa 4: limpieza de la base de Puno.

Qué hace (todas las reglas salen de los diccionarios del INEI):
  1. Convierte los códigos especiales ("no sabe", "fuera de rango") en vacíos (NaN).
  2. Corrige las escalas: el INEI guarda algunos números sin punto decimal.
  3. Elimina a los niños sin hemoglobina medida (sin ella no hay variable objetivo).
  4. Traduce los códigos a etiquetas legibles y agrupa categorías con pocos casos.
  5. Pone nombres claros a las columnas y define los tipos de datos.

Importante: aquí NO se imputan (rellenan) los vacíos. Rellenar con la media o
la moda usa información de todos los niños; si se hiciera antes de separar
entrenamiento y prueba, habría fuga de datos. Eso lo hará el Pipeline (Etapa 7).
Las reglas de esta etapa son fijas y se aplican fila por fila, así que no
"aprenden" nada de los datos y pueden hacerse antes de dividir.
"""

import numpy as np
import pandas as pd

from src.carga import RAIZ

RUTA_BASE = RAIZ / "data" / "processed" / "puno_ninos.csv"
RUTA_LIMPIA = RAIZ / "data" / "processed" / "puno_limpio.csv"

# --- Recodificaciones (código del INEI -> categoría) -----------------------
# Se agrupan categorías parecidas porque, con 527 niños, muchas tendrían
# solo 1 a 10 casos y el modelo no podría aprender nada de ellas.

SEXO = {1: "hombre", 2: "mujer"}

AREA = {1: "urbano", 2: "rural"}

RIQUEZA = {1: "1_mas_pobre", 2: "2_pobre", 3: "3_medio", 4: "4_rico", 5: "5_mas_rico"}

# Nivel educativo de la madre (v106 y hc61 usan los mismos códigos 0-3).
EDUCACION = {0: "sin_educacion_o_primaria", 1: "sin_educacion_o_primaria",
             2: "secundaria", 3: "superior"}

# Lengua materna de la madre (s119). En Puno solo aparecen 1, 2 y 10.
LENGUA = {1: "quechua", 2: "aimara", 10: "castellano"}

# Agua para beber (hv201): red pública (dentro, fuera de la vivienda o pilón)
# frente a cualquier otra fuente (pozo, río, manantial, cisterna, etc.).
AGUA = {11: "red_publica", 12: "red_publica", 13: "red_publica",
        21: "otra", 22: "otra", 41: "otra", 43: "otra", 51: "otra",
        61: "otra", 71: "otra", 96: "otra"}

# Servicio higiénico (hv205).
DESAGUE = {11: "red_publica", 12: "red_publica",
           21: "letrina_o_pozo", 22: "letrina_o_pozo",
           23: "letrina_o_pozo", 24: "letrina_o_pozo",
           31: "sin_servicio", 32: "sin_servicio", 96: "sin_servicio"}

# Material del piso (hv213): tierra frente a piso acabado.
PISO = {11: "tierra", 21: "acabado", 31: "acabado", 32: "acabado",
        33: "acabado", 34: "acabado", 96: "acabado"}

# Combustible para cocinar (hv226): limpio (electricidad o gas) frente a
# sólido (leña, bosta, carbón, kerosene...). El humo de los combustibles
# sólidos se relaciona con la salud respiratoria y la anemia.
COMBUSTIBLE = {1: "limpio", 2: "limpio", 3: "limpio",
               5: "solido", 6: "solido", 7: "solido", 8: "solido",
               9: "solido", 10: "solido", 11: "solido", 96: "solido"}

# Códigos especiales que significan "dato no válido".
NO_SABE_EDUCACION = 8       # hc61: 8 = "No sabe"
LIMITE_HC70 = 9996          # hc70: 9996, 9997, 9998 = fuera de rango / marcado


def cargar_base_puno():
    """Lee la base unida de la Etapa 3.

    hhid y caseid se leen como texto para no perder los espacios iniciales.
    """
    return pd.read_csv(RUTA_BASE, dtype={"hhid": str, "caseid": str})


def limpiar(df):
    """Aplica todas las reglas de limpieza y devuelve una base nueva."""
    df = df.copy()

    # 1. Códigos especiales -> NaN
    df["hc61"] = df["hc61"].replace(NO_SABE_EDUCACION, np.nan)
    df.loc[df["hc70"] >= LIMITE_HC70, "hc70"] = np.nan

    # 2. Escalas: el INEI guarda la hemoglobina x10 y el puntaje z x100.
    df["hc53"] = df["hc53"] / 10    # 148 -> 14.8 g/dl
    df["hc56"] = df["hc56"] / 10
    df["hc70"] = df["hc70"] / 100   # -124 -> -1.24 desviaciones estándar
    df["hv005"] = df["hv005"] / 1_000_000  # factor de ponderación (6 decimales)

    # 3. Solo niños con hemoglobina medida (hc55 = 0 significa "Medido").
    df = df[(df["hc55"] == 0) & df["hc53"].notna()]

    # 4. Educación de la madre: usamos v106 (respondida por la propia madre).
    #    Si la madre no fue entrevistada, usamos hc61 (dato del cuestionario del hogar).
    educacion = df["v106"].fillna(df["hc61"])

    # 5. Construimos la base limpia con nombres claros.
    limpia = pd.DataFrame({
        # Identificadores (no son predictores)
        "hhid": df["hhid"],
        "nino_linea": df["hc0"].astype(int),
        "conglomerado": df["hv001"].astype(int),
        "peso_muestral": df["hv005"],

        # Hemoglobina: SOLO para construir la variable objetivo (Etapa 6).
        # Nunca deben entrar al modelo como predictores.
        "hb_medida": df["hc53"],          # g/dl, sin ajustar
        "hb_ajustada_inei": df["hc56"],   # g/dl, ajustada por el INEI
        "anemia_nivel_inei": df["hc57"].astype(int),  # 1 grave ... 4 sin anemia

        # Niño
        "edad_meses": df["hc1"],
        "sexo": df["hc27"].map(SEXO),
        "orden_nacimiento": df["hc64"],
        "talla_edad_z": df["hc70"],

        # Madre
        "edad_madre": df["v012"],
        "educacion_madre": educacion.map(EDUCACION),
        "lengua_madre": df["s119"].map(LENGUA),

        # Hogar y vivienda
        "altitud_m": df["hv040"],
        "area": df["hv025"].map(AREA),
        "personas_hogar": df["hv009"],
        "ninos_menores_5": df["hv014"],
        "riqueza": df["hv270"].map(RIQUEZA),
        "agua": df["hv201"].map(AGUA),
        "desague": df["hv205"].map(DESAGUE),
        "electricidad": df["hv206"].map({0: "no", 1: "si"}),
        "piso": df["hv213"].map(PISO),
        "combustible": df["hv226"].map(COMBUSTIBLE),
    })

    return limpia.reset_index(drop=True)


def crear_base_limpia(guardar=True):
    """Ejecuta la etapa completa: leer, limpiar y (opcional) guardar en CSV."""
    limpia = limpiar(cargar_base_puno())
    if guardar:
        limpia.to_csv(RUTA_LIMPIA, index=False)
    return limpia


if __name__ == "__main__":
    # Prueba rápida: python -m src.limpieza
    base = crear_base_limpia()
    print(f"Base limpia: {base.shape[0]} niños, {base.shape[1]} columnas\n")
    print("Valores vacíos por columna (los rellenará el Pipeline):")
    vacios = base.isna().sum()
    print(vacios[vacios > 0].to_string())
