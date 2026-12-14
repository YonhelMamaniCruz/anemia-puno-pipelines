"""
Etapa 9: evaluación e interpretación de los modelos.

  - Matriz de confusión: aciertos y errores, con predicciones de validación
    cruzada (cada niño es predicho por un modelo que NO lo vio al entrenar).
  - Importancia por permutación (bosque aleatorio): cuánto empeora la AUC si
    se "desordena" una variable. Se calcula en los datos de prueba de cada partición.
  - Razones de momios (odds ratios) de la regresión logística: hacia dónde y
    cuánto mueve cada variable la probabilidad de anemia.

Importante: son ASOCIACIONES, no causas. Un modelo predictivo no demuestra
que una variable provoque anemia.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.eda import AZUL, GRIS, NARANJA, _guardar
from src.modelado import SEMILLA, bosque_aleatorio, regresion_logistica
from src.pipeline import CreadorVariables, construir_pipeline, nombres_variables, separar_X_y

NOMBRES_OBJETIVO = {"anemia_antigua": "Ajuste antiguo (INEI 2019)",
                    "anemia_nueva": "Ajuste nuevo (OMS 2024)"}


def particiones():
    """5 particiones estratificadas (una sola vez, para que cada niño tenga
    exactamente una predicción)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


# --- Matriz de confusión --------------------------------------------------------

def predicciones_vc(modelo, X, y):
    """Probabilidad de anemia de cada niño, predicha sin haberlo visto."""
    return cross_val_predict(modelo, X, y, cv=particiones(), method="predict_proba")[:, 1]


def grafico_matrices_confusion(df):
    """Matriz de confusión del bosque aleatorio con cada objetivo."""
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4.2))
    for eje, objetivo in zip(ejes, NOMBRES_OBJETIVO):
        X, y = separar_X_y(df, objetivo)
        probabilidad = predicciones_vc(construir_pipeline(bosque_aleatorio()), X, y)
        matriz = confusion_matrix(y, probabilidad >= 0.5)

        eje.imshow(matriz, cmap="Blues", vmin=0, vmax=matriz.max() * 1.3)
        for (fila, columna), valor in np.ndenumerate(matriz):
            porcentaje = valor / matriz[fila].sum()  # % dentro de la clase real
            eje.text(columna, fila, f"{valor}\n({porcentaje:.0%})", ha="center",
                     va="center", fontsize=11, color="#191919")
        eje.set_xticks([0, 1], ["sin anemia", "con anemia"])
        eje.set_yticks([0, 1], ["sin anemia", "con anemia"])
        eje.set_xlabel("Predicción del modelo")
        eje.set_ylabel("Realidad")
        eje.grid(False)
        recall = matriz[1, 1] / matriz[1].sum()
        eje.set_title(f"{NOMBRES_OBJETIVO[objetivo]}\nDetecta {recall:.0%} de los niños con anemia",
                      loc="left", fontsize=10)
    fig.suptitle("Matriz de confusión del bosque aleatorio (validación cruzada)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _guardar(fig, "11_matrices_confusion.png")
    return fig


# --- Importancia por permutación --------------------------------------------------

def importancia_permutacion(df, objetivo):
    """Importancia de cada variable original para el bosque aleatorio.

    En cada partición: se entrena con 4/5 de los niños y, en el 1/5 restante,
    se desordena una variable a la vez (10 veces) y se mide cuánto baja la AUC.
    Como se trabaja con las columnas originales, la importancia de edad_meses
    incluye también la del grupo de edad que se crea a partir de ella.
    """
    X, y = separar_X_y(df, objetivo)
    importancias = []
    for entrena, prueba in particiones().split(X, y):
        modelo = construir_pipeline(bosque_aleatorio()).fit(X.iloc[entrena], y.iloc[entrena])
        resultado = permutation_importance(modelo, X.iloc[prueba], y.iloc[prueba],
                                           scoring="roc_auc", n_repeats=10, random_state=0)
        importancias.append(resultado.importances_mean)
    return pd.Series(np.mean(importancias, axis=0), index=X.columns).sort_values(ascending=False)


def grafico_importancia(importancias, n=8):
    """Las n variables más importantes con cada objetivo."""
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for eje, (objetivo, serie) in zip(ejes, importancias.items()):
        principales = serie.head(n).iloc[::-1]
        eje.barh(principales.index, principales.values, color=AZUL, height=0.6)
        for y, valor in enumerate(principales.values):
            eje.text(max(valor, 0) + 0.002, y, f"{valor:.3f}", va="center", fontsize=9)
        eje.set_title(NOMBRES_OBJETIVO[objetivo], loc="left", fontsize=10)
        eje.grid(axis="y", visible=False)
    fig.supxlabel("Caída de la AUC al desordenar la variable", fontsize=10)
    fig.suptitle("La edad del niño es, de lejos, la variable más importante",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _guardar(fig, "12_importancia_variables.png")
    return fig


# --- Razones de momios de la regresión logística -------------------------------------

def razones_de_momios(df, objetivo="anemia_antigua"):
    """Razón de momios (odds ratio) de cada variable en la regresión logística.

    - Mayor que 1: se asocia con MÁS probabilidad de anemia.
    - Menor que 1: se asocia con MENOS probabilidad de anemia.
    - Numéricas (escaladas): efecto de aumentar 1 desviación estándar.
    - Categóricas: el One-Hot crea una columna por categoría; se comparan
      las categorías de una misma variable entre sí.
    El modelo se entrena con todos los niños porque aquí se busca describir
    la relación, no medir el desempeño (eso ya se hizo con validación cruzada).
    """
    X, y = separar_X_y(df, objetivo)
    modelo = construir_pipeline(regresion_logistica()).fit(X, y)
    coeficientes = modelo.named_steps["modelo"].coef_[0]
    nombres = [n.split("__", 1)[1] for n in nombres_variables(modelo)]  # quita "num__"/"cat__"
    return pd.Series(np.exp(coeficientes), index=nombres).sort_values()


def grafico_momios(momios, n=8):
    """Las n variables que más aumentan y las n que más disminuyen el riesgo."""
    seleccion = pd.concat([momios.head(n), momios.tail(n)])
    colores = [AZUL if valor < 1 else NARANJA for valor in seleccion]

    fig, eje = plt.subplots(figsize=(8, 6))
    eje.barh(seleccion.index, np.log(seleccion.values), color=colores, height=0.6)
    for y, valor in enumerate(seleccion.values):
        x = np.log(valor)
        eje.text(x + (0.02 if x >= 0 else -0.02), y, f"{valor:.2f}", va="center",
                 ha="left" if x >= 0 else "right", fontsize=9)
    eje.axvline(0, color="#191919", linewidth=1)
    limite = np.abs(np.log(seleccion.values)).max() * 1.35
    eje.set_xlim(-limite, limite)
    eje.set_xticks([])  # la escala es logarítmica: se leen los valores escritos
    eje.text(-limite * 0.97, len(seleccion) - 0.3, "← menos anemia", color=AZUL,
             fontsize=9, va="top")
    eje.text(limite * 0.97, -0.7, "más anemia →", color=NARANJA, fontsize=9, ha="right")
    eje.set_xlabel("Razón de momios (escala logarítmica; 1 = sin efecto)")
    eje.set_title("Regresión logística: razones de momios (ajuste antiguo)", loc="left")
    eje.grid(axis="y", visible=False)
    fig.tight_layout()
    _guardar(fig, "13_razones_de_momios.png")
    return fig


# --- La altitud según el método de ajuste ------------------------------------------

def anemia_por_piso(df):
    """% de anemia por piso altitudinal con cada método."""
    datos = CreadorVariables().transform(df)
    orden = ["selva_yunga_quechua", "suni", "puna_janca"]
    tabla = datos.groupby("piso_altitudinal")[list(NOMBRES_OBJETIVO)].mean().reindex(orden) * 100
    tabla["ninos"] = datos["piso_altitudinal"].value_counts().reindex(orden)
    return tabla


def grafico_anemia_por_piso(df):
    """Con el ajuste antiguo, más altitud = más anemia; con el nuevo, no."""
    tabla = anemia_por_piso(df)
    etiquetas = ["< 3500 m\nselva/yunga/quechua", "3500-3999 m\nsuni", "≥ 4000 m\npuna/janca"]
    etiquetas = [f"{e}\n(n={n})" for e, n in zip(etiquetas, tabla["ninos"])]
    x = np.arange(len(tabla))
    ancho = 0.38

    fig, eje = plt.subplots(figsize=(7, 4.2))
    series = [("anemia_antigua", AZUL, -ancho / 2), ("anemia_nueva", NARANJA, ancho / 2)]
    for columna, color, desplazamiento in series:
        barras = eje.bar(x + desplazamiento, tabla[columna], width=ancho - 0.02, color=color,
                         label=NOMBRES_OBJETIVO[columna])
        for barra, valor in zip(barras, tabla[columna]):
            eje.text(barra.get_x() + barra.get_width() / 2, valor + 1.5, f"{valor:.0f}%",
                     ha="center", fontsize=9)
    eje.set_xticks(x, etiquetas)
    eje.set_ylim(0, 100)
    eje.set_ylabel("Niños con anemia (%)")
    eje.legend(frameon=False, loc="upper left")
    eje.set_title("Con el ajuste antiguo, la anemia sube con la altitud; con el nuevo, no",
                  loc="left")
    fig.tight_layout()
    _guardar(fig, "14_anemia_por_piso_altitudinal.png")
    return fig
