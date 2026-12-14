# Anemia infantil en Puno: preprocesamiento con pipelines

**Autor:** Yonhel Mamani Cruz (código 230327)
**Tema:** Semana 3 – Preprocesamiento con pipelines

## Pregunta

¿Qué características del niño, de la madre y del hogar permiten predecir la anemia
en niños de 6 a 59 meses en el departamento de Puno?

## Datos

Encuesta Demográfica y de Salud Familiar (ENDES) 2019, del INEI.
Descarga: https://proyectos.inei.gob.pe/microdatos/ → Consulta por encuestas → ENDES → 2019 → Único.

| Módulo | Nombre | Archivos usados |
|---|---|---|
| 64 | Características del Hogar | RECH0 |
| 65 | Características de la Vivienda | RECH23 |
| 66 | Datos Básicos de MEF | REC0111, REC91 |
| 74 | Peso y talla – Anemia | RECH6 |

Los `.zip` originales (formato SPSS) están en `data/raw/`.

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
`hc56` y `hc57` del INEI. Siguiendo al INEI, solo se incluye a los niños que durmieron
en la vivienda la noche anterior (`hv103 = 1`).

**Fuentes:**
- INEI (2023). *Metodología del Indicador de Anemia en Niñas y Niños de 6 a 59 Meses*.
  Centro de Investigación y Desarrollo, págs. 26–33.
  https://cdn.www.gob.pe/uploads/document/file/6088704/5387581-metodologia-del-indicador-de-anemia.pdf
- WHO (2024). *Guideline on haemoglobin cutoffs to define anaemia in individuals and populations*.
  Geneva: World Health Organization. Tabla 2 (cortes) y Tabla 4, nota b (ajuste por altitud).
  https://www.who.int/publications/i/item/9789240088542
- Ministerio de Salud del Perú. RM N.° 251-2024-MINSA (adopta los criterios OMS 2024).

## Estructura

```
data/raw/          datos originales del INEI
data/processed/    base unida y filtrada para Puno
notebooks/         análisis principal
src/               funciones de carga, preprocesamiento y pipeline
reports/figures/   gráficos
```

## Cómo reproducir

> Se completará en la etapa final del proyecto.

1. Clonar el repositorio.
2. Crear un entorno virtual e instalar dependencias:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Abrir la carpeta en Positron y ejecutar el notebook de `notebooks/`.
