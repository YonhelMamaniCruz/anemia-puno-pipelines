"""
Etapa 5: análisis exploratorio (EDA) con gráficos.

Cada función dibuja un gráfico, lo guarda en reports/figures/ y devuelve la figura.
Para explorar usamos la clasificación OFICIAL del INEI (anemia_nivel_inei),
porque la variable objetivo propia se construye recién en la Etapa 6.
"""

import matplotlib.pyplot as plt
import pandas as pd

from src.carga import RAIZ

CARPETA_FIGURAS = RAIZ / "reports" / "figures"

# Colores (paleta categórica validada para daltonismo) y estilo sobrio.
AZUL = "#257de0"
NARANJA = "#f47230"
GRIS = "#666666"
UMBRAL_ANEMIA = 11.0  # g/dl: por debajo hay anemia en niños de 6 a 59 meses (OMS)

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#191919",
    "xtick.color": GRIS,
    "ytick.color": GRIS,
})


def agregar_anemia_inei(df):
    """Agrega la columna anemia_inei: 1 si el INEI la clasifica con anemia
    (niveles 1 grave, 2 moderada o 3 leve), 0 si no (nivel 4)."""
    df = df.copy()
    df["anemia_inei"] = (df["anemia_nivel_inei"] < 4).astype(int)
    return df


def agregar_grupo_edad(df):
    """Agrega grupos de edad del niño en meses: 6-11, 12-23, 24-35, 36-47, 48-59."""
    df = df.copy()
    df["grupo_edad"] = pd.cut(
        df["edad_meses"],
        bins=[5, 11, 23, 35, 47, 59],
        labels=["6-11", "12-23", "24-35", "36-47", "48-59"],
    )
    return df


def _guardar(fig, nombre):
    CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(CARPETA_FIGURAS / nombre, bbox_inches="tight", dpi=150)


def grafico_hemoglobina(df):
    """Hemoglobina medida vs ajustada por altitud: el ajuste cambia todo."""
    fig, ejes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    bordes = [x / 2 for x in range(10, 37)]  # intervalos de 0.5 g/dl, de 5 a 18

    series = [
        ("hb_medida", "Hemoglobina medida (sin ajustar)", AZUL),
        ("hb_ajustada_inei", "Hemoglobina ajustada por altitud (INEI 2019)", NARANJA),
    ]
    for eje, (columna, titulo, color) in zip(ejes, series):
        eje.hist(df[columna], bins=bordes, color=color, edgecolor="white", linewidth=1)
        eje.axvline(UMBRAL_ANEMIA, color="#191919", linestyle="--", linewidth=1.2)
        porcentaje = (df[columna] < UMBRAL_ANEMIA).mean() * 100
        eje.set_title(f"{titulo}: {porcentaje:.0f}% bajo 11 g/dl", loc="left")
        eje.set_ylabel("Niños")
    ejes[0].text(UMBRAL_ANEMIA - 0.1, ejes[0].get_ylim()[1] * 0.9, "umbral 11 g/dl",
                 ha="right", color="#191919", fontsize=9)
    ejes[1].set_xlabel("Hemoglobina (g/dl)")
    fig.suptitle("Sin ajustar por altitud casi ningún niño de Puno tendría anemia",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _guardar(fig, "01_hemoglobina_medida_vs_ajustada.png")
    return fig


def grafico_altitud(df):
    """Hemoglobina medida según la altitud del conglomerado."""
    fig, eje = plt.subplots(figsize=(7, 4))
    eje.scatter(df["altitud_m"], df["hb_medida"], s=22, color=AZUL, alpha=0.5,
                edgecolor="white", linewidth=0.5)
    correlacion = df["altitud_m"].corr(df["hb_medida"])
    eje.set_title(f"A más altitud, más hemoglobina medida (correlación = {correlacion:.2f})",
                  loc="left")
    eje.set_xlabel("Altitud del conglomerado (m s. n. m.)")
    eje.set_ylabel("Hemoglobina medida (g/dl)")
    fig.tight_layout()
    _guardar(fig, "02_hemoglobina_vs_altitud.png")
    return fig


def prevalencia_por(df, columna):
    """Tabla con el % de anemia y el número de niños en cada categoría."""
    tabla = df.groupby(columna, observed=True)["anemia_inei"].agg(["mean", "size"])
    tabla.columns = ["prevalencia", "ninos"]
    tabla["prevalencia"] = tabla["prevalencia"] * 100
    return tabla


def grafico_edad(df):
    """Prevalencia de anemia por grupo de edad del niño."""
    tabla = prevalencia_por(df, "grupo_edad")
    total = df["anemia_inei"].mean() * 100

    fig, eje = plt.subplots(figsize=(7, 4))
    barras = eje.bar(tabla.index.astype(str), tabla["prevalencia"], color=AZUL, width=0.6)
    eje.axhline(total, color=GRIS, linestyle="--", linewidth=1)
    eje.text(4.4, total + 1.5, f"Puno: {total:.0f}%", ha="right", color=GRIS, fontsize=9)
    for barra, (_, fila) in zip(barras, tabla.iterrows()):
        eje.text(barra.get_x() + barra.get_width() / 2, fila["prevalencia"] + 1.5,
                 f"{fila['prevalencia']:.0f}%\n(n={int(fila['ninos'])})",
                 ha="center", va="bottom", fontsize=9, color="#191919")
    eje.set_ylim(0, 100)
    eje.set_title("La anemia golpea más entre los 6 y 23 meses", loc="left")
    eje.set_xlabel("Edad del niño (meses)")
    eje.set_ylabel("Niños con anemia (%)")
    fig.tight_layout()
    _guardar(fig, "03_anemia_por_edad.png")
    return fig


# Orden lógico de las categorías en los gráficos.
ORDEN = {
    "lengua_madre": ["aimara", "quechua", "castellano"],
    "educacion_madre": ["sin_educacion_o_primaria", "secundaria", "superior"],
    "riqueza": ["1_mas_pobre", "2_pobre", "3_medio", "4_rico", "5_mas_rico"],
    "area": ["rural", "urbano"],
    "combustible": ["solido", "limpio"],
    "piso": ["tierra", "acabado"],
}


def grafico_factores(df):
    """Prevalencia de anemia según características de la madre y del hogar."""
    factores = [
        ("lengua_madre", "Lengua materna de la madre"),
        ("educacion_madre", "Educación de la madre"),
        ("riqueza", "Índice de riqueza"),
        ("area", "Área de residencia"),
        ("combustible", "Combustible para cocinar"),
        ("piso", "Piso de la vivienda"),
    ]
    total = df["anemia_inei"].mean() * 100

    fig, ejes = plt.subplots(3, 2, figsize=(9, 8))
    for eje, (columna, titulo) in zip(ejes.flat, factores):
        # Orden fijo de las categorías (de arriba hacia abajo en el gráfico).
        tabla = prevalencia_por(df, columna).reindex(ORDEN[columna])
        etiquetas = [f"{c} (n={n})" for c, n in zip(tabla.index, tabla["ninos"])]
        eje.barh(etiquetas, tabla["prevalencia"], color=AZUL, height=0.6)
        eje.axvline(total, color=GRIS, linestyle="--", linewidth=1)
        for y, valor in enumerate(tabla["prevalencia"]):
            eje.text(valor + 3, y, f"{valor:.0f}%", va="center", fontsize=9)
        eje.set_xlim(0, 100)
        eje.invert_yaxis()  # la primera categoría arriba
        eje.set_title(titulo, loc="left")
        eje.grid(axis="y", visible=False)
    fig.suptitle(f"La anemia es alta en todos los grupos; destacan la lengua aimara\n"
                 f"y el quintil más pobre (línea punteada = promedio de Puno, {total:.0f}%)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.supxlabel("Niños con anemia (%)", fontsize=10)
    fig.tight_layout()
    _guardar(fig, "04_anemia_por_factores.png")
    return fig


def grafico_vacios(df):
    """Cuántos datos faltan en cada columna (los rellenará el Pipeline)."""
    vacios = df.isna().sum()
    vacios = vacios[vacios > 0].sort_values()

    fig, eje = plt.subplots(figsize=(7, 3))
    eje.barh(vacios.index, vacios.values, color=GRIS, height=0.6)
    for y, valor in enumerate(vacios.values):
        eje.text(valor + 0.5, y, f"{valor} ({valor / len(df):.0%})", va="center", fontsize=9)
    eje.set_title("Datos faltantes: pocos, pero el modelo necesita rellenarlos", loc="left")
    eje.set_xlabel("Niños sin el dato")
    eje.grid(axis="y", visible=False)
    fig.tight_layout()
    _guardar(fig, "05_datos_faltantes.png")
    return fig


# --- Gráficos de la Etapa 6: ajuste antiguo vs nuevo ----------------------

def grafico_ajustes(df):
    """Cuánto se resta a la hemoglobina según la altitud, con cada método."""
    # Importamos aquí para no crear una dependencia circular entre módulos.
    import numpy as np
    from src.objetivo import ajuste_antiguo, ajuste_nuevo

    altitudes = np.arange(0, 5101, 10)
    fig, eje = plt.subplots(figsize=(7, 4))
    eje.plot(altitudes, ajuste_antiguo(altitudes), color=AZUL, linewidth=2)
    eje.plot(altitudes, ajuste_nuevo(altitudes), color=NARANJA, linewidth=2)
    # Etiquetas directas al final de cada línea (en lugar de leyenda).
    eje.text(5120, ajuste_antiguo(np.array(5100)), "Antiguo (INEI 2019)",
             color="#191919", va="center", fontsize=9)
    eje.text(5120, ajuste_nuevo(np.array(5100)), "Nuevo (OMS 2024)",
             color="#191919", va="center", fontsize=9)
    # Franja donde vive la mayoría de niños de Puno (percentiles 10 a 90).
    p10, p90 = df["altitud_m"].quantile([0.10, 0.90])
    eje.axvspan(p10, p90, color="#e5e5e5", zorder=0)
    eje.text((p10 + p90) / 2, 0.2, "mayoría de\nniños de Puno", ha="center",
             fontsize=8, color=GRIS)
    eje.set_xlim(0, 5100)
    eje.set_title("Sobre unos 3200 m el ajuste nuevo resta menos hemoglobina", loc="left")
    eje.set_xlabel("Altitud (m s. n. m.)")
    eje.set_ylabel("Ajuste restado a la Hb (g/dl)")
    fig.tight_layout()
    _guardar(fig, "06_ajuste_antiguo_vs_nuevo.png")
    return fig


def grafico_metodos(df):
    """Prevalencia de anemia por edad con el método antiguo y el nuevo."""
    import numpy as np

    tabla = df.groupby("grupo_edad", observed=True)[["anemia_antigua", "anemia_nueva"]].mean() * 100
    x = np.arange(len(tabla))
    ancho = 0.38

    fig, eje = plt.subplots(figsize=(7, 4))
    series = [("anemia_antigua", "Antiguo (INEI 2019)", AZUL, -ancho / 2),
              ("anemia_nueva", "Nuevo (OMS 2024)", NARANJA, ancho / 2)]
    for columna, nombre, color, desplazamiento in series:
        barras = eje.bar(x + desplazamiento, tabla[columna], width=ancho - 0.02,
                         color=color, label=nombre)
        for barra, valor in zip(barras, tabla[columna]):
            eje.text(barra.get_x() + barra.get_width() / 2, valor + 1.5, f"{valor:.0f}%",
                     ha="center", fontsize=8, color="#191919")
    eje.set_xticks(x, tabla.index.astype(str))
    eje.set_ylim(0, 100)
    eje.legend(frameon=False, loc="upper right")
    total_a = df["anemia_antigua"].mean() * 100
    total_n = df["anemia_nueva"].mean() * 100
    eje.set_title(f"Con el ajuste nuevo la anemia en Puno baja de {total_a:.0f}% a {total_n:.0f}%",
                  loc="left")
    eje.set_xlabel("Edad del niño (meses)")
    eje.set_ylabel("Niños con anemia (%)")
    fig.tight_layout()
    _guardar(fig, "07_anemia_antiguo_vs_nuevo.png")
    return fig
