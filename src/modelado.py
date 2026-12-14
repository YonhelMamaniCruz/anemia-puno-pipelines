"""
Etapa 8: modelado y comparaciones.

Todas las evaluaciones usan validación cruzada estratificada REPETIDA:
5 particiones x 10 repeticiones = 50 evaluaciones por modelo. Con solo 507
niños, una sola división entrenamiento/prueba da resultados muy inestables;
promediar 50 evaluaciones da una cifra mucho más confiable.

Comparaciones:
  1. Sin pipeline (incorrecto) vs con pipeline (correcto), con dos ejemplos:
     a) imputar y escalar antes de dividir;
     b) codificar la comunidad con su % de anemia antes de dividir.
  2. Variantes del pipeline: media vs mediana, con/sin escalado,
     con/sin transformador propio.
  3. Regresión logística vs bosque aleatorio, con el objetivo antiguo y el nuevo.
Siempre se incluye un modelo "tonto" (DummyClassifier) como línea base.
"""

import warnings

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src.pipeline import construir_pipeline, separar_X_y

SEMILLA = 42

# Métricas: la exactitud sola engaña cuando una clase es más frecuente.
METRICAS = {
    "roc_auc": "roc_auc",      # capacidad de ordenar: 0.5 = azar, 1 = perfecto
    "f1": "f1",                # equilibrio entre precisión y recall
    "recall": "recall",        # de los niños CON anemia, ¿cuántos detecta?
    "precision": "precision",  # de los que el modelo marca con anemia, ¿cuántos la tienen?
    "accuracy": "accuracy",    # % de aciertos totales
}


def validacion_cruzada():
    """5 particiones estratificadas, repetidas 10 veces con distinto orden."""
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEMILLA)


def regresion_logistica():
    # class_weight="balanced": da más peso a la clase menos frecuente, para que
    # el modelo no se limite a predecir siempre la clase mayoritaria.
    return LogisticRegression(max_iter=1000, class_weight="balanced")


def bosque_aleatorio():
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,   # hojas con al menos 5 niños: evita memorizar
        class_weight="balanced",
        random_state=SEMILLA,
        n_jobs=-1,
    )


def evaluar(modelo, X, y, nombre):
    """Validación cruzada de un modelo (o pipeline). Devuelve una fila de resultados.

    Si la regresión logística no converge (pasa cuando no se escala), se anota
    en la columna "converge" en lugar de llenar la pantalla de advertencias.
    """
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", ConvergenceWarning)
        resultados = cross_validate(modelo, X, y, cv=validacion_cruzada(), scoring=METRICAS)
    no_converge = any(issubclass(a.category, ConvergenceWarning) for a in avisos)

    fila = {"configuracion": nombre}
    for metrica in METRICAS:
        valores = resultados[f"test_{metrica}"]
        fila[metrica] = valores.mean()
        fila[f"{metrica}_de"] = valores.std()  # desviación estándar entre las 50 evaluaciones
    fila["converge"] = "no" if no_converge else "sí"
    return fila


def tabla(filas):
    """Convierte una lista de resultados en una tabla ordenada."""
    return pd.DataFrame(filas).set_index("configuracion").round(3)


# --- 1. Sin pipeline vs con pipeline -----------------------------------------

def preprocesar_todo_antes(X):
    """FORMA INCORRECTA: imputa, escala y codifica con TODOS los datos antes
    de dividir. Las medias, desviaciones y categorías incluyen a los niños que
    luego servirán de prueba: eso es fuga de datos."""
    preprocesador = construir_pipeline()[:-1]  # el mismo pipeline, sin el modelo
    return preprocesador.fit_transform(X)       # fit con TODOS los datos


def anemia_por_comunidad_antes(df, objetivo):
    """FORMA INCORRECTA: % de anemia de la comunidad (conglomerado) calculado
    con TODOS los niños, incluido el propio niño y los que serán de prueba.
    Es como darle al modelo una pista sobre la respuesta."""
    return df.groupby("conglomerado")[objetivo].transform("mean")


def comparar_fuga(df, objetivo="anemia_antigua"):
    X, y = separar_X_y(df, objetivo)
    filas = [
        evaluar(DummyClassifier(strategy="stratified", random_state=SEMILLA), X, y,
                "línea base (azar)"),

        # a) Imputar y escalar.
        # Incorrecto: preprocesamiento fuera de la validación cruzada.
        evaluar(regresion_logistica(), preprocesar_todo_antes(X), y,
                "a) sin pipeline: imputar y escalar antes de dividir"),
        # Correcto: el pipeline completo se ajusta dentro de cada partición.
        evaluar(construir_pipeline(regresion_logistica()), X, y,
                "a) con pipeline: imputar y escalar dentro de la VC"),
    ]

    # b) Codificar la comunidad con su % de anemia.
    X_comunidad = X.assign(
        anemia_comunidad=anemia_por_comunidad_antes(df, objetivo),
        conglomerado=df["conglomerado"],
    )
    filas.append(evaluar(
        construir_pipeline(regresion_logistica(), numericas_extra=["anemia_comunidad"]),
        X_comunidad, y,
        "b) sin pipeline: % de anemia de la comunidad antes de dividir"))
    filas.append(evaluar(
        construir_pipeline(regresion_logistica(), codificar_conglomerado=True),
        X_comunidad, y,
        "b) con pipeline: TargetEncoder de la comunidad dentro de la VC"))

    # Fuga EXTREMA (solo para comparar, NUNCA se hace en el modelo real):
    # usar la hemoglobina medida como predictor. El modelo "adivina" la anemia
    # porque la respuesta está dentro de los datos de entrada.
    X_con_hb = X.assign(hb_medida=df["hb_medida"])
    pipeline_con_hb = construir_pipeline(regresion_logistica(), numericas_extra=["hb_medida"])
    filas.append(evaluar(pipeline_con_hb, X_con_hb, y,
                         "fuga de variable: hemoglobina como predictor"))
    return tabla(filas)


# --- 2. Variantes del pipeline ------------------------------------------------

def comparar_variantes(df, objetivo="anemia_antigua"):
    X, y = separar_X_y(df, objetivo)
    variantes = [
        ("media + escalado + variables nuevas (base)", dict(imputacion="mean")),
        ("mediana + escalado + variables nuevas", dict(imputacion="median")),
        ("media + SIN escalado + variables nuevas", dict(imputacion="mean", escalar=False)),
        ("media + escalado + SIN variables nuevas", dict(imputacion="mean", variables_nuevas=False)),
    ]
    filas = [evaluar(construir_pipeline(regresion_logistica(), **opciones), X, y, nombre)
             for nombre, opciones in variantes]
    return tabla(filas)


# --- 3. Modelos y objetivo antiguo vs nuevo -------------------------------------

def comparar_objetivos(df):
    filas = []
    for objetivo, etiqueta in [("anemia_antigua", "antiguo"), ("anemia_nueva", "nuevo")]:
        X, y = separar_X_y(df, objetivo)
        modelos = [
            ("línea base (azar)", DummyClassifier(strategy="stratified", random_state=SEMILLA)),
            ("regresión logística", construir_pipeline(regresion_logistica())),
            ("bosque aleatorio", construir_pipeline(bosque_aleatorio())),
        ]
        for nombre, modelo in modelos:
            fila = evaluar(modelo, X, y, f"{etiqueta} · {nombre}")
            fila["prevalencia_%"] = 100 * y.mean()
            filas.append(fila)
    return tabla(filas)


# --- Guardar resultados y graficar ---------------------------------------------

def guardar_tabla(resultados, nombre):
    """Guarda una tabla de resultados en reports/ como CSV."""
    from src.carga import RAIZ
    resultados.to_csv(RAIZ / "reports" / f"{nombre}.csv")


def grafico_auc(resultados, titulo, archivo):
    """ROC-AUC promedio de cada configuración, con su variación (± 1 desviación
    estándar entre las 50 evaluaciones). 0.5 = adivinar al azar."""
    import matplotlib.pyplot as plt
    from src.eda import AZUL, GRIS, _guardar

    datos = resultados.iloc[::-1]  # la primera configuración arriba
    fig, eje = plt.subplots(figsize=(10, 0.55 * len(datos) + 1.6))
    eje.errorbar(datos["roc_auc"], range(len(datos)), xerr=datos["roc_auc_de"],
                 fmt="o", color=AZUL, ecolor=GRIS, elinewidth=1.5, capsize=3, markersize=8)
    for y, valor in enumerate(datos["roc_auc"]):
        eje.text(valor, y + 0.25, f"{valor:.2f}", ha="center", fontsize=9, color="#191919")
    eje.axvline(0.5, color=GRIS, linestyle="--", linewidth=1)
    eje.set_yticks(range(len(datos)), datos.index)
    eje.set_xlim(0.35, 1.02)
    eje.set_ylim(-0.6, len(datos) - 0.3)
    eje.set_xlabel("ROC-AUC en validación cruzada (0.5 = azar, 1 = perfecto)")
    eje.grid(axis="y", visible=False)
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _guardar(fig, archivo)
    return fig
