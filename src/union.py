"""
Etapa 3: integración de los módulos de la ENDES 2019 y filtro de Puno.

Cada fila del resultado es UN NIÑO de 6 a 59 meses que vive en Puno, con:
  - sus datos (RECH6) y si durmió en la vivienda la noche anterior (RECH1),
  - los datos de su hogar (RECH0) y de su vivienda (RECH23),
  - los datos de su madre (REC0111 y REC91), si la madre fue entrevistada.

Llaves de unión (verificadas con los datos):
  - hhid:   identifica al hogar. Une RECH6, RECH0 y RECH23.
  - hhid + hc0 (número de orden del niño) = hhid + hvidx en RECH1.
  - caseid: identifica a la mujer entrevistada. Es el hhid seguido del número
            de línea de la mujer escrito en 3 caracteres alineados a la derecha.
            Ejemplo: hhid '      000100201' + línea 2 -> '      000100201  2'.
            Para el niño, la línea de su madre está en hc60.
"""

import pandas as pd

from src.carga import RAIZ, leer_tabla

CODIGO_PUNO = 21  # hv024: 21 = Puno (según las etiquetas del INEI)

# Columnas que tomamos de cada tabla (todas verificadas en los diccionarios).
COLUMNAS = {
    "rech6": [
        "hhid", "hc0",   # llave del niño: hogar + número de orden en el hogar
        "hc1",           # edad en meses
        "hc27",          # sexo (1 hombre, 2 mujer)
        "hc64",          # número de orden de nacimiento
        "hc70",          # talla/edad, desviación estándar OMS (desnutrición crónica)
        "hc61",          # nivel educativo de la madre (según el cuestionario del hogar)
        "hc60",          # número de línea de la madre en el hogar
        # Variables de hemoglobina: SOLO para construir el objetivo (Etapa 6),
        # nunca como predictores (serían fuga de datos).
        "hc53",          # hemoglobina medida (g/dl x10)
        "hc55",          # resultado de la medición de hemoglobina
        "hc56",          # hemoglobina ajustada por altitud por el INEI (g/dl x10)
        "hc57",          # nivel de anemia según el INEI
    ],
    "rech0": [
        "hhid",
        "hv001",         # conglomerado
        "hv005",         # factor de ponderación
        "hv024",         # región (departamento)
        "hv025",         # área: 1 urbano, 2 rural
        "hv040",         # altitud del conglomerado en metros
        "hv009",         # número de personas en el hogar
        "hv014",         # número de niños menores de 5 años
    ],
    "rech1": [
        "hhid",
        "hvidx",         # número de orden de la persona en el hogar (= hc0 del niño)
        "hv103",         # ¿durmió aquí anoche? (1 sí, 0 no)
    ],
    "rech23": [
        "hhid",
        "hv201",         # fuente de agua para beber
        "hv205",         # tipo de servicio higiénico
        "hv206",         # tiene electricidad
        "hv213",         # material del piso
        "hv226",         # combustible para cocinar
        "hv270",         # índice de riqueza (quintiles)
        "shregion",      # región natural (costa, sierra, selva)
        "shprovin",      # provincia
    ],
    "rec0111": [
        "caseid",
        "v012",          # edad de la madre
        "v106",          # nivel educativo más alto de la madre
    ],
    "rec91": [
        "caseid",
        "s119",          # lengua materna de la madre
    ],
}


def construir_caseid(hhid, linea):
    """Construye el caseid de la madre a partir del hhid y su número de línea.

    Ejemplo: construir_caseid('      000100201', 2) -> '      000100201  2'
    Si la línea es un código especial (993, 994, 995 = la madre no está o no
    fue entrevistada) o falta, devuelve None: ese niño no tendrá datos de madre.
    """
    if pd.isna(linea) or linea >= 990:
        return None
    return hhid + str(int(linea)).rjust(3)


def unir_modulos():
    """Une las cinco tablas en una sola, con una fila por niño (todo el Perú)."""
    ninos = leer_tabla("rech6", COLUMNAS["rech6"])
    hogar = leer_tabla("rech0", COLUMNAS["rech0"])
    miembros = leer_tabla("rech1", COLUMNAS["rech1"])
    vivienda = leer_tabla("rech23", COLUMNAS["rech23"])
    madre = leer_tabla("rec0111", COLUMNAS["rec0111"])
    lengua = leer_tabla("rec91", COLUMNAS["rec91"])

    # Llave para unir al niño con su madre.
    ninos["caseid"] = [construir_caseid(h, l) for h, l in zip(ninos["hhid"], ninos["hc60"])]

    # Unión "left": conservamos a todos los niños aunque falte algún dato.
    # validate="many_to_one" comprueba que del lado derecho no haya llaves
    # repetidas (si las hubiera, se duplicarían niños y daría error).
    # En RECH1 el número de orden se llama hvidx; en RECH6, hc0.
    miembros = miembros.rename(columns={"hvidx": "hc0"})
    df = ninos.merge(miembros, on=["hhid", "hc0"], how="left", validate="one_to_one")
    df = df.merge(hogar, on="hhid", how="left", validate="many_to_one")
    df = df.merge(vivienda, on="hhid", how="left", validate="many_to_one")
    df = df.merge(madre, on="caseid", how="left", validate="many_to_one")
    df = df.merge(lengua, on="caseid", how="left", validate="many_to_one")
    return df


def filtrar_puno(df):
    """Se queda con la población del estudio, igual que el indicador oficial
    del INEI (Metodología del Indicador de Anemia en Niñas y Niños de 6 a 59
    Meses, INEI 2023, págs. 28-33):
      - niños de Puno (hv024 = 21),
      - de 6 a 59 meses (la anemia infantil se mide desde los 6 meses),
      - que durmieron en la vivienda la noche anterior (hv103 = 1).
    """
    es_puno = df["hv024"] == CODIGO_PUNO
    edad_ok = df["hc1"].between(6, 59)  # incluye 6 y 59
    durmio_aqui = df["hv103"] == 1
    return df[es_puno & edad_ok & durmio_aqui].reset_index(drop=True)


def crear_base_puno(guardar=True):
    """Ejecuta la etapa completa: unir, filtrar y (opcional) guardar en CSV."""
    df = filtrar_puno(unir_modulos())
    if guardar:
        ruta = RAIZ / "data" / "processed" / "puno_ninos.csv"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(ruta, index=False)
    return df


if __name__ == "__main__":
    # Prueba rápida: python -m src.union
    base = crear_base_puno()
    print(f"Niños de Puno (6-59 meses): {len(base)} filas, {base.shape[1]} columnas")
    print(f"Con datos de la madre: {base['v012'].notna().sum()}")
    print(f"Con lengua materna:    {base['s119'].notna().sum()}")
    print(f"Con hemoglobina:       {base['hc53'].notna().sum()}")
