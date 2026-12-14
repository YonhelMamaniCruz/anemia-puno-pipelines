"""
Etapa 6: variable objetivo (anemia) con dos ajustes de hemoglobina por altitud.

En la altura hay menos oxígeno y el cuerpo produce más hemoglobina. Para saber
si un niño tiene anemia, se resta a su hemoglobina medida un "ajuste por
altitud" y el resultado se compara con un punto de corte.

Este paso DEFINE la variable objetivo (y). Por eso va aquí, en la preparación
de datos, y NO dentro del Pipeline de las variables predictoras (X).
Las columnas de hemoglobina nunca se usan como predictores.

----------------------------------------------------------------------------
1) AJUSTE ANTIGUO (el que usaba el INEI en la ENDES 2019; fórmula CDC/PNSS)
   Fuente: INEI (2023). Metodología del Indicador de Anemia en Niñas y Niños
   de 6 a 59 Meses. Centro de Investigación y Desarrollo, págs. 26 y 29-33.

     alt = (altitud en metros / 1000) * 3.3        (altitud en miles de pies)
     ajuste (g/dl) = -0.032 * alt + 0.022 * alt^2
     Hb ajustada = Hb medida - ajuste
     Sin ajuste por debajo de 1000 m s. n. m. (pág. 26).
     Anemia: Hb ajustada < 11.0 g/dl para todos los niños de 6 a 59 meses.

   Comprobación: con estas reglas, y truncando a 1 decimal, se reproduce el
   100 % de hc56 (Hb ajustada) y de hc57 (nivel de anemia) publicados por el INEI.

2) AJUSTE NUEVO (OMS 2024, adoptado en el Perú por la RM 251-2024-MINSA)
   Fuente: WHO (2024). Guideline on haemoglobin cutoffs to define anaemia in
   individuals and populations. Geneva: World Health Organization.
   Tabla 2 (puntos de corte) y Tabla 4, nota b (ajuste por altitud).

     ajuste (g/L) = 0.0056384 * altitud + 0.0000003 * altitud^2   (altitud en metros)
     ajuste (g/dl) = ajuste (g/L) / 10
     Sin ajuste por debajo de 500 m (Tabla 4: de 1 a 499 m el ajuste es 0).
     Anemia: Hb ajustada < 10.5 g/dl de 6 a 23 meses
             Hb ajustada < 11.0 g/dl de 24 a 59 meses
----------------------------------------------------------------------------
"""

import numpy as np


def truncar_1_decimal(valor):
    """Deja un solo decimal cortando (sin redondear), como lo hace el INEI.

    Ejemplo: 10.79 -> 10.7. Se suma un número muy pequeño (1e-9) para evitar
    errores de la aritmética decimal de la computadora (10.8 guardado como
    10.7999999...).
    """
    return np.floor(valor * 10 + 1e-9) / 10


def ajuste_antiguo(altitud_m):
    """Ajuste por altitud del INEI 2019 (fórmula CDC/PNSS), en g/dl."""
    alt = (altitud_m / 1000) * 3.3
    ajuste = -0.032 * alt + 0.022 * alt ** 2
    # np.where(condición, si se cumple, si no se cumple)
    return np.where(altitud_m >= 1000, ajuste, 0.0)


def ajuste_nuevo(altitud_m):
    """Ajuste por altitud de la OMS 2024 (RM 251-2024-MINSA), en g/dl."""
    ajuste_g_l = 0.0056384 * altitud_m + 0.0000003 * altitud_m ** 2
    return np.where(altitud_m >= 500, ajuste_g_l / 10, 0.0)


def punto_corte_antiguo(edad_meses):
    """Corte del INEI 2019: 11.0 g/dl para todos los niños de 6 a 59 meses."""
    return np.full(len(edad_meses), 11.0)


def punto_corte_nuevo(edad_meses):
    """Corte OMS 2024: 10.5 g/dl de 6 a 23 meses; 11.0 g/dl de 24 a 59 meses."""
    return np.where(edad_meses <= 23, 10.5, 11.0)


def crear_objetivo(df):
    """Agrega la hemoglobina ajustada y la anemia (0/1) con los dos métodos.

    Columnas nuevas:
      hb_aj_antigua, anemia_antigua  -> método INEI 2019
      hb_aj_nueva,   anemia_nueva    -> método OMS 2024
    """
    df = df.copy()
    altitud = df["altitud_m"]
    edad = df["edad_meses"]
    hb = df["hb_medida"]

    df["hb_aj_antigua"] = truncar_1_decimal(hb - ajuste_antiguo(altitud))
    df["hb_aj_nueva"] = truncar_1_decimal(hb - ajuste_nuevo(altitud))

    # 1 = con anemia, 0 = sin anemia
    df["anemia_antigua"] = (df["hb_aj_antigua"] < punto_corte_antiguo(edad)).astype(int)
    df["anemia_nueva"] = (df["hb_aj_nueva"] < punto_corte_nuevo(edad)).astype(int)
    return df


def verificar_contra_inei(df):
    """Comprueba que el ajuste antiguo reproduce los valores oficiales del INEI.

    Devuelve el % de niños en que coinciden:
      - la hemoglobina ajustada (nuestra vs hc56) y
      - la anemia sí/no (nuestra vs hc57: niveles 1, 2 y 3 = con anemia).
    """
    hb_igual = np.isclose(df["hb_aj_antigua"], df["hb_ajustada_inei"])
    anemia_inei = (df["anemia_nivel_inei"] < 4).astype(int)
    anemia_igual = df["anemia_antigua"] == anemia_inei
    return {
        "hb_ajustada_coincide_%": 100 * hb_igual.mean(),
        "anemia_coincide_%": 100 * anemia_igual.mean(),
    }


def comparar_prevalencias(df, columna_grupo=None):
    """% de niños con anemia según cada método (opcionalmente por grupo)."""
    columnas = ["anemia_antigua", "anemia_nueva"]
    if columna_grupo is None:
        return (df[columnas].mean() * 100).round(1)
    tabla = df.groupby(columna_grupo, observed=True)[columnas].mean() * 100
    tabla["ninos"] = df.groupby(columna_grupo, observed=True).size()
    return tabla.round(1)
