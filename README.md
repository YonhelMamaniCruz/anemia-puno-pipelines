# Anemia infantil en Puno: preprocesamiento con pipelines

**Autor:** Yonhel Mamani Cruz (código 230327)  
**Tema:** Preprocesamiento con pipelines  
**Herramientas:** Python, scikit-learn, Positron

## Entregables

| Entregable | Enlace |
|---|---|
| Video explicativo (YouTube) | [https://youtu.be/30YkpebjVaI](https://youtu.be/30YkpebjVaI) |
| Informe del proyecto (PDF) | [entregables/Informe_Anemia_Puno_Pipelines.pdf](entregables/Informe_Anemia_Puno_Pipelines.pdf) |
| Ficha de entrega de una página (PDF) | [entregables/Ficha_Entrega_Yonhel_Mamani.pdf](entregables/Ficha_Entrega_Yonhel_Mamani.pdf) |
| Diapositivas del video (PDF / PPTX) | [PDF](entregables/DiapositivasPipelines.pdf) · [PPTX](entregables/Presentacion_Anemia_Puno.pptx) |
| Notebook con el análisis completo | [notebooks/anemia_puno.ipynb](notebooks/anemia_puno.ipynb) |

El código LaTeX del informe y de la ficha está en `entregables/latex/`
(se compila desde esa carpeta; toma los gráficos de `reports/figures/`).

## Pregunta

¿Qué características del niño, de la madre y del hogar permiten predecir la anemia
en niños de 6 a 59 meses en el departamento de Puno?

## Resultados principales

| | Resultado |
|---|---|
| Niños analizados | 507 niños de Puno de 6 a 59 meses (ENDES 2019) |
| Anemia con el ajuste antiguo (INEI 2019) | **58 %** (6–35 meses, ponderada: 69.9 %, igual a la cifra oficial) |
| Anemia con el ajuste nuevo (OMS 2024) | **35 %** |
| Mejor modelo (bosque aleatorio), ROC-AUC | 0.68 con el ajuste antiguo, 0.62 con el nuevo (azar = 0.50) |
| Variable más importante | Edad del niño (riesgo máximo de 6 a 23 meses) |

1. **La predicción es modesta.** Las variables de la encuesta (niño, madre, hogar) superan al azar,
   pero no capturan las causas directas de la anemia (dieta, parásitos, infecciones, suplementación).
2. **La edad es lo que más pesa**, seguida de la altitud, la talla para la edad y la lengua materna de
   la madre (los hijos de madres aimaras tienen más riesgo, razón de momios 1.68).
3. **El ajuste por altitud cambia las conclusiones.** Con la fórmula antigua la anemia sube con la
   altitud (23 % → 58 % → 68 %); con la nueva, no (36 % → 36 % → 25 %). La fórmula antigua
   restaba demasiada hemoglobina en la altura.
4. **Fuga de datos:** calcular el % de anemia de la comunidad con todos los niños antes de dividir
   infla la ROC-AUC de 0.66 a 0.81. Dentro del pipeline vuelve a su valor real.

![Fuga de datos](reports/figures/08_fuga_de_datos.png)
![Anemia por piso altitudinal](reports/figures/14_anemia_por_piso_altitudinal.png)

## Datos

Encuesta Demográfica y de Salud Familiar (ENDES) 2019, del INEI.
Descarga: https://proyectos.inei.gob.pe/microdatos/ → Consulta por encuestas → ENDES → 2019 → Único.

| Módulo | Nombre | Archivos usados |
|---|---|---|
| 64 | Características del Hogar | RECH0, RECH1 |
| 65 | Características de la Vivienda | RECH23 |
| 66 | Datos Básicos de MEF | REC0111, REC91 |
| 74 | Peso y talla – Anemia | RECH6 |

Los `.zip` originales (formato SPSS) ya están en `data/raw/`; el código los descomprime solo.

**Población:** niños de Puno (`hv024 = 21`) de 6 a 59 meses que durmieron en la vivienda la noche
anterior (`hv103 = 1`) y con hemoglobina medida (`hc55 = 0`), igual que el indicador oficial del INEI.

**Uniones:** `hhid` une niño, hogar y vivienda; `hhid + hc0 = hhid + hvidx` une con RECH1; y la madre
se une con `caseid = hhid + línea de la madre (hc60)` en 3 caracteres alineados a la derecha.

## Variable objetivo: anemia ajustada por altitud

La hemoglobina sube con la altitud, así que se ajusta antes de compararla con el punto de corte.
Se construye la anemia de dos formas y se comparan:

| | Antiguo (INEI 2019, fórmula CDC/PNSS) | Nuevo (OMS 2024, RM 251-2024-MINSA) |
|---|---|---|
| Ajuste (g/dl) | −0.032·alt + 0.022·alt², con alt = (metros/1000)·3.3 | (0.0056384·m + 0.0000003·m²) / 10 |
| Se aplica desde | 1000 m s. n. m. | 500 m s. n. m. |
| Corte 6–23 meses | Hb ajustada < 11.0 g/dl | Hb ajustada < 10.5 g/dl |
| Corte 24–59 meses | Hb ajustada < 11.0 g/dl | Hb ajustada < 11.0 g/dl |

El ajuste antiguo (truncado a 1 decimal) reproduce el 100 % de las variables oficiales
`hc56` y `hc57` del INEI en los 20 085 niños medidos de todo el Perú.

El ajuste define la variable objetivo (`y`), por eso se calcula en la preparación de datos
y **no** dentro del Pipeline de las variables predictoras (`X`). Ninguna variable de hemoglobina
(`hc53`, `hc56`, `hc57`) se usa como predictor.

**Fuentes:**
- INEI (2023). *Metodología del Indicador de Anemia en Niñas y Niños de 6 a 59 Meses*.
  Centro de Investigación y Desarrollo, págs. 26–33.
  https://cdn.www.gob.pe/uploads/document/file/6088704/5387581-metodologia-del-indicador-de-anemia.pdf
- WHO (2024). *Guideline on haemoglobin cutoffs to define anaemia in individuals and populations*.
  Geneva: World Health Organization. Tabla 2 (cortes) y Tabla 4, nota b (ajuste por altitud).
  https://www.who.int/publications/i/item/9789240088542
- Ministerio de Salud del Perú. RM N.° 251-2024-MINSA (adopta los criterios OMS 2024).
- Pulgar Vidal, J. (1941). *Las ocho regiones naturales del Perú* (pisos altitudinales).

## El pipeline

```
Pipeline
├── 1. crear_variables  → CreadorVariables (transformador propio):
│                          piso altitudinal (selva/yunga/quechua, suni, puna/janca) y grupo de edad
├── 2. preprocesar      → ColumnTransformer
│      ├── numéricas:   SimpleImputer (media o mediana) + StandardScaler
│      └── categóricas: SimpleImputer (más frecuente) + OneHotEncoder(handle_unknown="ignore")
└── 3. modelo           → LogisticRegression o RandomForestClassifier
```

Evaluación con validación cruzada estratificada repetida (5 particiones × 10 repeticiones),
con ROC-AUC, F1, recall, precisión y exactitud, frente a una línea base que adivina al azar.

## Estructura

```
data/raw/            .zip originales del INEI (los .sav descomprimidos no se suben)
data/processed/      puno_ninos.csv (base unida) y puno_limpio.csv (base limpia)
notebooks/           anemia_puno.ipynb: análisis completo, etapas 2 a 9
entregables/         informe, ficha de entrega y diapositivas (PDF) con su código LaTeX
src/
  carga.py           Etapa 2: descomprime y lee los .sav
  union.py           Etapa 3: une los módulos y filtra Puno
  limpieza.py        Etapa 4: códigos especiales, escalas, etiquetas
  eda.py             Etapa 5: gráficos exploratorios
  objetivo.py        Etapa 6: ajuste por altitud antiguo y nuevo
  pipeline.py        Etapa 7: ColumnTransformer y transformador propio
  modelado.py        Etapa 8: validación cruzada y comparaciones
  evaluacion.py      Etapa 9: matriz de confusión, importancias, razones de momios
reports/figures/     gráficos (01 a 14)
reports/*.csv        tablas de resultados de la Etapa 8
requirements.txt     dependencias
```

## Cómo reproducir

Requisitos: Python 3.11 o superior (probado con Python 3.13) y Git.

1. Clonar el repositorio:
   ```
   git clone https://github.com/YonhelMamaniCruz/anemia-puno-pipelines.git
   cd anemia-puno-pipelines
   ```
2. Crear un entorno virtual e instalar las dependencias:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)
   source .venv/bin/activate       (macOS / Linux)
   pip install -r requirements.txt
   ```
3. Abrir la carpeta en **Positron**, abrir `notebooks/anemia_puno.ipynb`, elegir el intérprete
   de `.venv` y ejecutar **Run All**. Tarda unos 3 minutos y regenera los datos procesados,
   los gráficos de `reports/figures/` y las tablas de `reports/`.

También se puede regenerar cada etapa desde la terminal (en la carpeta del proyecto):
```
python -m src.carga       # Etapa 2: lee las tablas
python -m src.union       # Etapa 3: crea data/processed/puno_ninos.csv
python -m src.limpieza    # Etapa 4: crea data/processed/puno_limpio.csv
```

Los resultados son reproducibles: todas las particiones y modelos usan semillas fijas.
