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
