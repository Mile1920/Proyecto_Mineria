# Predicción de Riesgo Cardiovascular — Framingham Heart Study
### Proyecto Final · Minería de Datos · Universidad Franz Tamayo

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange?logo=scikit-learn)
![H2O](https://img.shields.io/badge/H2O-AutoML-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Descripción del Proyecto

Este proyecto aplica técnicas de **minería de datos** al dataset clínico **Framingham Heart Study** con el objetivo de predecir el riesgo de enfermedad coronaria en los próximos 10 años (`TenYearCHD`) en pacientes adultos.

El dataset contiene **4.240 registros** y **16 variables** clínicas, demográficas y de hábitos de vida. Se siguió la metodología **CRISP-DM** en todas las etapas del proyecto.

---

## Objetivos

- Comprender y explorar la estructura de los datos clínicos mediante un EDA completo.
- Predecir el riesgo cardiovascular (`TenYearCHD`) utilizando modelos supervisados de clasificación.
- Identificar grupos naturales de pacientes mediante modelos de clusterización no supervisada.
- Comunicar los hallazgos con visualizaciones claras y narrativa orientada a impacto clínico.

---

## Estructura del Repositorio

```
Proyecto_Mineria/
│
├── Data/
│   └── framingham.csv               # Dataset original del Framingham Heart Study
│
├── notebooks/
│   ├── eda.ipynb                    # Análisis Exploratorio de Datos (EDA)
│   ├── 02_entendimiento_datos.ipynb # Entendimiento detallado de variables
│   ├── h3_1_Regresion_Logistica.ipynb        # Modelo: Regresión Logística
│   ├── h3_2_Arboles_de_decisión_clasificacion.ipynb  # Árbol de Decisión (Clasificación)
│   ├── h3_3_Arboles_de_decisión_regresion.ipynb      # Árbol de Decisión (Regresión)
│   ├── h3_4_Regresion_Lineal.ipynb           # Regresión Lineal
│   ├── h3_5_h20_clasificacion.ipynb          # H2O AutoML (Clasificación)
│   ├── h4_1_clusterizacion.ipynb             # Conceptos de Clustering
│   └── Clusterizacion.ipynb                  # K-Means aplicado al dataset
│
├── results/
│   ├── grafico_riesgo_clusters.png  # Riesgo CHD por cluster
│   ├── scatter_clusters.png         # Dispersión Edad vs Presión Sistólica
│   └── heatmap_clusters.png         # Perfil promedio por cluster
│
├── docs/
│   └── Proyecto_Final_Mineria.pdf   # Documentación técnica completa
│
├── Datasets.py                      # Script auxiliar de carga de datos
└── README.md
```

---

## Dataset — Framingham Heart Study

| Variable | Descripción | Tipo |
|---|---|---|
| `male` | Sexo (1=Masculino, 0=Femenino) | Binaria |
| `age` | Edad en años | Numérica |
| `education` | Nivel educativo (1–4) | Ordinal |
| `currentSmoker` | Fumador actual (1=Sí) | Binaria |
| `cigsPerDay` | Cigarrillos por día | Numérica |
| `BPMeds` | Medicación antihipertensiva | Binaria |
| `prevalentStroke` | Antecedente de derrame cerebral | Binaria |
| `prevalentHyp` | Hipertensión diagnosticada | Binaria |
| `diabetes` | Diabetes diagnosticada | Binaria |
| `totChol` | Colesterol total (mg/dL) | Numérica |
| `sysBP` | Presión arterial sistólica (mmHg) | Numérica |
| `diaBP` | Presión arterial diastólica (mmHg) | Numérica |
| `BMI` | Índice de masa corporal | Numérica |
| `heartRate` | Frecuencia cardíaca (lpm) | Numérica |
| `glucose` | Glucosa en sangre (mg/dL) | Numérica |
| `TenYearCHD` | ⭐ **Variable objetivo**: riesgo en 10 años (1=Riesgo) | Binaria |

> El dataset presenta desbalance de clases: ~85% sin riesgo / ~15% con riesgo.

---

## Modelos Implementados

### Clasificación (Variable objetivo: `TenYearCHD`)

| Modelo | Notebook | Descripción |
|---|---|---|
| Regresión Logística | `h3_1_Regresion_Logistica.ipynb` | Modelo base de referencia con ajuste de umbral óptimo |
| Árbol de Decisión | `h3_2_Arboles_de_decisión_clasificacion.ipynb` | Mejor modelo de clasificación; optimizado con GridSearchCV |
| H2O AutoML | `h3_5_h20_clasificacion.ipynb` | Ensemble automático con GBM, XGBoost, Deep Learning y Stacked Ensembles |

### Regresión (Variable objetivo: `BMI` / `cigsPerDay`)

| Modelo | Notebook | Descripción |
|---|---|---|
| Regresión Lineal | `h3_4_Regresion_Lineal.ipynb` | Regresión simple y múltiple con interpretación de coeficientes |
| Árbol de Decisión | `h3_3_Arboles_de_decisión_regresion.ipynb` | Regresión no lineal con CART |

### Clusterización (No supervisado)

| Modelo | Notebook | Descripción |
|---|---|---|
| K-Means (k=3) | `Clusterizacion.ipynb` | Segmentación de pacientes por perfil de riesgo cardiovascular |

---

## Resultados Principales

### Clasificación

| Modelo | Tasa de Detección (Recall Clase 1) | Pacientes en Riesgo Detectados* |
|---|---|---|
| Regresión Logística | 43.4% | ~325 pacientes |
| **Árbol de Decisión** | **64.9%** | **~480 pacientes** |

> *Extrapolado al total del estudio (4.240 pacientes). El Árbol de Decisión detecta **155 pacientes en riesgo adicionales** vs la Regresión Logística.

### Clusterización — 3 Perfiles de Paciente

| Cluster | Perfil | % Riesgo CHD |
|---|---|---|
| Cluster 0 | Jóvenes con Bajo Riesgo | ~10% |
| Cluster 1 | Adultos con Riesgo Moderado | ~20% |
| Cluster 2 | Hipertensos de Alto Riesgo  | ~40% |

> **Silhouette Score K-Means:** Ver notebook `Clusterizacion.ipynb` — sección evaluación.

---

## Cómo Ejecutar el Proyecto

### 1. Clonar el repositorio
```bash
git clone https://github.com/Mile1920/Proyecto_Mineria.git
cd Proyecto_Mineria
```

### 2. Instalar dependencias
```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels gower kmodes
# Para H2O AutoML:
pip install h2o
conda install -c conda-forge openjdk=11 -y
```

### 3. Colocar el dataset
Asegúrate de que el archivo `framingham.csv` esté en la carpeta `/Data/`.

### 4. Ejecutar los notebooks en orden
```
1. eda.ipynb
2. 02_entendimiento_datos.ipynb
3. h3_1_Regresion_Logistica.ipynb
4. h3_2_Arboles_de_decisión_clasificacion.ipynb
5. h3_3_Arboles_de_decisión_regresion.ipynb
6. h3_4_Regresion_Lineal.ipynb
7. h3_5_h20_clasificacion.ipynb
8. h4_1_clusterizacion.ipynb
9. Clusterizacion.ipynb
```

---

## Tecnologías Utilizadas

- **Python 3.10+**
- `pandas`, `numpy` — Manipulación de datos
- `matplotlib`, `seaborn` — Visualización
- `scikit-learn` — Modelos predictivos y métricas
- `statsmodels` — Regresión estadística
- `h2o` — AutoML
- `gower`, `kmodes` — Clusterización con datos mixtos

---

## Equipo

> Proyecto desarrollado para la asignatura **Minería de Datos**  
> Carrera de Ingeniería de Sistemas — **Universidad Franz Tamayo**  
> Docente: Enrique Alejandro Laurel Cossio · Abril–Mayo 2026
> Integrantes: Aviza Veliz Maide Milenka / Chuquimia Zambrana Madai Melanye
---

## 📄 Licencia

Este proyecto fue desarrollado con fines académicos.
