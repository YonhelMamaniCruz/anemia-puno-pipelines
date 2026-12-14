"""
Etapa 7: Pipeline de preprocesamiento con scikit-learn.

Idea central: TODO lo que "aprende" de los datos (la media para imputar, la
desviación estándar para escalar, las categorías para codificar) debe
aprenderse SOLO con los datos de entrenamiento. Un Pipeline lo garantiza:
cuando se llama a pipeline.fit(X_entrenamiento, y), cada paso hace fit con
esos datos; luego, con datos nuevos, solo aplica transform.

Estructura:
    Pipeline
    ├── 1. crear_variables  -> transformador propio (piso altitudinal, grupo de edad)
    ├── 2. preprocesar      -> ColumnTransformer
    │      ├── numéricas:   SimpleImputer (media o mediana) + StandardScaler
    │      └── categóricas: SimpleImputer (más frecuente) + OneHotEncoder
    └── 3. modelo           -> LogisticRegression o RandomForestClassifier
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# --- Variables predictoras (X) ----------------------------------------------
# Ninguna se deriva de la hemoglobina: eso sería fuga de datos.

VARIABLES_NUMERICAS = [
    "edad_meses",        # edad del niño
    "orden_nacimiento",  # 1 = primer hijo, 2 = segundo...
    "talla_edad_z",      # desnutrición crónica (puntaje z talla/edad, OMS)
    "edad_madre",
    "altitud_m",
    "personas_hogar",
    "ninos_menores_5",
]

VARIABLES_CATEGORICAS = [
    "sexo",
    "educacion_madre",
    "lengua_madre",
    "area",
    "riqueza",
    "agua",
    "desague",
    "electricidad",
    "piso",
    "combustible",
]

# Las crea el transformador propio (por eso no están en la base limpia).
VARIABLES_NUEVAS = ["piso_altitudinal", "grupo_edad"]

# Columnas que NUNCA pueden entrar al modelo (son la hemoglobina o la anemia).
COLUMNAS_PROHIBIDAS = [
    "hb_medida", "hb_ajustada_inei", "anemia_nivel_inei",
    "hb_aj_antigua", "hb_aj_nueva", "anemia_antigua", "anemia_nueva",
]


def separar_X_y(df, objetivo):
    """Separa las variables predictoras (X) de la variable objetivo (y).

    objetivo: "anemia_antigua" o "anemia_nueva".
    """
    X = df[VARIABLES_NUMERICAS + VARIABLES_CATEGORICAS].copy()
    y = df[objetivo].copy()
    # Control de seguridad contra fuga de datos.
    assert not set(X.columns) & set(COLUMNAS_PROHIBIDAS), "¡Hemoglobina dentro de X!"
    return X, y


# --- Transformador propio -----------------------------------------------------

class CreadorVariables(BaseEstimator, TransformerMixin):
    """Crea dos variables nuevas a partir de las que ya existen.

    1. piso_altitudinal (a partir de altitud_m), según las regiones naturales
       de Pulgar Vidal (J. Pulgar Vidal, "Las ocho regiones naturales del Perú", 1941):
         - "selva_yunga_quechua": menos de 3500 m (pocos niños en Puno, se agrupan)
         - "suni":                de 3500 a 3999 m (altiplano: Puno, Juliaca)
         - "puna_janca":          4000 m o más
    2. grupo_edad (a partir de edad_meses): "6-11", "12-23", "24-35", "36-59".
       De 6 a 23 meses el niño crece rápido y necesita más hierro.

    Sigue las reglas de scikit-learn: tiene fit() y transform().
    fit() no aprende nada porque los límites son fijos (no dependen de los
    datos); aun así, estar dentro del Pipeline asegura que se aplique igual
    en entrenamiento, en prueba y con niños nuevos.
    """

    def fit(self, X, y=None):
        return self  # nada que aprender

    def transform(self, X):
        X = X.copy()  # nunca modificar los datos originales
        X["piso_altitudinal"] = pd.cut(
            X["altitud_m"],
            bins=[-1, 3500, 4000, 7000],
            right=False,  # [-1, 3500), [3500, 4000), [4000, 7000)
            labels=["selva_yunga_quechua", "suni", "puna_janca"],
        ).astype(str)
        X["grupo_edad"] = pd.cut(
            X["edad_meses"],
            bins=[5, 11, 23, 35, 59],  # (5, 11], (11, 23], (23, 35], (35, 59]
            labels=["6-11", "12-23", "24-35", "36-59"],
        ).astype(str)
        return X


# --- Construcción del Pipeline -----------------------------------------------

def construir_pipeline(modelo=None, imputacion="mean", escalar=True, variables_nuevas=True,
                       numericas_extra=(), codificar_conglomerado=False):
    """Arma el Pipeline completo.

    modelo:           estimador de scikit-learn (por defecto, regresión logística).
    imputacion:       "mean" (media) o "median" (mediana) para las numéricas.
    escalar:          True usa StandardScaler; False deja los números como están.
    variables_nuevas: True incluye el transformador propio.
    numericas_extra:  columnas numéricas adicionales. Solo se usa en la
                      demostración de fuga de datos (Etapa 8); el modelo real
                      no la usa.
    codificar_conglomerado: True agrega el conglomerado (la comunidad del niño)
                      codificado con TargetEncoder: cada comunidad se reemplaza
                      por su % de anemia aprendido SOLO con entrenamiento.
    """
    if modelo is None:
        modelo = LogisticRegression(max_iter=1000)

    numericas = Pipeline([
        ("imputar", SimpleImputer(strategy=imputacion)),
        ("escalar", StandardScaler() if escalar else "passthrough"),
    ])
    categoricas = Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("codificar", OneHotEncoder(handle_unknown="ignore")),
    ])

    columnas_categoricas = VARIABLES_CATEGORICAS + (VARIABLES_NUEVAS if variables_nuevas else [])
    transformadores = [
        ("num", numericas, VARIABLES_NUMERICAS + list(numericas_extra)),
        ("cat", categoricas, columnas_categoricas),
    ]
    if codificar_conglomerado:
        # TargetEncoder usa la variable objetivo (y) para codificar: por eso
        # es justo el tipo de paso que DEBE ir dentro del Pipeline.
        transformadores.append(
            ("comunidad", TargetEncoder(target_type="binary", random_state=0), ["conglomerado"]))
    preprocesar = ColumnTransformer(transformadores)

    pasos = []
    if variables_nuevas:
        pasos.append(("crear_variables", CreadorVariables()))
    pasos.append(("preprocesar", preprocesar))
    pasos.append(("modelo", modelo))
    return Pipeline(pasos)


def nombres_variables(pipeline):
    """Nombres de las columnas que recibe el modelo (después del One-Hot)."""
    return pipeline.named_steps["preprocesar"].get_feature_names_out()
