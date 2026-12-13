# Bank Marketing — Pipeline de Ciencia de Datos y Machine Learning

## 1. Descripción del proyecto

Este proyecto implementa un pipeline integral de Ciencia de Datos para analizar el conjunto de datos **Bank Marketing**, publicado por el repositorio de datos de la University of California, Irvine (UCI).

El objetivo es desarrollar un flujo automatizado que permita obtener los datos, procesarlos, almacenarlos en una base de datos relacional y aplicar modelos de Machine Learning para predecir si un cliente aceptará una oferta de depósito a plazo fijo como resultado de una campaña de marketing telefónico.

El proyecto integra distintas etapas del ciclo de vida de los datos:

- **Ingesta:** descarga automática del conjunto de datos desde UCI.
- **Transformación:** procesamiento de datos mediante Polars y DuckDB.
- **Almacenamiento:** persistencia de los datos en SQLite utilizando SQLAlchemy 2.0.
- **Machine Learning:** preparación de variables, entrenamiento, optimización de hiperparámetros y evaluación de modelos.
- **Exportación:** almacenamiento de las métricas de evaluación y del modelo seleccionado.

El flujo completo se ejecuta mediante un único punto de entrada, lo que permite reproducir el proceso de manera ordenada.

## 2. Objetivo del análisis

El problema se plantea como una tarea de **clasificación binaria supervisada**.

La variable objetivo es `y`, que indica si el cliente aceptó (`yes`) o no aceptó (`no`) la oferta de depósito a plazo fijo.

A partir de las características disponibles de los clientes y de la información de la campaña, se busca identificar patrones que permitan estimar la probabilidad de aceptación de la oferta.

Se entrenan y comparan dos algoritmos:

- Regresión Logística.
- Random Forest.

La comparación permite analizar el desempeño de distintos enfoques de clasificación y seleccionar el modelo con mejores resultados según la métrica F1-Score.

## 3. Fuente de datos

El conjunto de datos utilizado es **Bank Marketing**, disponible en el repositorio UCI Machine Learning Repository.

- Fuente: UCI Machine Learning Repository.
- Identificador del dataset: `222`.
- Cantidad de registros: 45.211.
- Cantidad de variables: 17.
- Tipo de problema: clasificación binaria.
- Variable objetivo: `y`.

Enlace a la fuente original:

https://archive.ics.uci.edu/dataset/222/bank+marketing

Los datos se obtienen mediante la biblioteca `ucimlrepo`, utilizando el identificador del conjunto de datos. No se requiere una API key para realizar esta descarga.

### Variables y datos faltantes

El conjunto de datos contiene variables relacionadas con características de los clientes, información financiera y detalles de las campañas de marketing.

Durante la inspección inicial se identifican valores faltantes en algunas variables, principalmente:

- `job`: 288 valores faltantes.
- `education`: 1.857 valores faltantes.
- `poutcome`: 36.959 valores faltantes.

Estos valores se conservan durante las etapas iniciales y se gestionan posteriormente mediante técnicas de imputación integradas en el pipeline de Machine Learning.

## 4. Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje principal del proyecto |
| Pandas | Manipulación y conversión de datos |
| Polars | Lectura y procesamiento de datos |
| DuckDB | Transformación y consulta de datos |
| SQLite | Almacenamiento relacional |
| SQLAlchemy 2.0 | Conexión y operaciones con la base de datos |
| Scikit-learn | Preprocesamiento y modelos de Machine Learning |
| GridSearchCV | Optimización de hiperparámetros |
| StratifiedKFold | Validación cruzada estratificada |
| Joblib | Serialización y almacenamiento del modelo |
| Python-dotenv | Gestión de variables de entorno |

## 5. Estructura del proyecto

La organización del repositorio separa las diferentes etapas del pipeline y los archivos generados durante su ejecución.

```text
bank-marketing-project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── database/
│
├── models/
│
├── reports/
│
├── docs/
│
├── src/
│   ├── __init__.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── download_data.py
│   │
│   ├── transformation/
│   │   ├── __init__.py
│   │   └── transform_data.py
│   │
│   ├── database/
│   │   ├── __init__.py
│   │   └── db_manager.py
│   │
│   ├── machine_learning/
│   │   ├── __init__.py
│   │   └── train_model.py
│   │
│   └── main.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

### Descripción de los directorios

- `data/raw/`: almacena los datos originales descargados desde UCI.
- `data/processed/`: contiene los datos transformados.
- `database/`: almacena la base de datos SQLite generada.
- `models/`: contiene el modelo de Machine Learning exportado.
- `reports/`: almacena los resultados y las métricas de evaluación.
- `docs/`: directorio destinado a la documentación complementaria.
- `src/`: contiene los módulos que implementan las distintas etapas del proyecto.

Los archivos de datos, la base de datos local y el modelo serializado se generan durante la ejecución y no necesitan estar incluidos en el repositorio.

## 6. Arquitectura del pipeline

El proyecto está organizado en cuatro etapas principales, coordinadas desde `src/main.py`.

### Etapa 1. Ingesta de datos

Módulo: `src/ingestion/download_data.py`

Se utiliza la biblioteca `ucimlrepo` para obtener el conjunto de datos desde UCI.

Se recuperan las variables predictoras y la variable objetivo, que posteriormente se integran en un único DataFrame de Pandas.

El conjunto de datos original se guarda en:

`data/raw/bank_marketing.csv`

### Etapa 2. Transformación de datos

Módulo: `src/transformation/transform_data.py`

Los datos originales se cargan utilizando Polars.

Se inspeccionan sus dimensiones, tipos de datos y valores faltantes.

Posteriormente, se utiliza DuckDB para ejecutar una consulta SQL sobre los datos y realizar la transformación correspondiente. El resultado se convierte nuevamente a un DataFrame de Polars.

Los datos procesados se guardan en:

`data/processed/bank_marketing_processed.csv`

### Etapa 3. Almacenamiento en base de datos

Módulo: `src/database/db_manager.py`

Los datos procesados se cargan y se almacenan en una base de datos SQLite.

Para gestionar la conexión y las operaciones de almacenamiento se utiliza SQLAlchemy 2.0.

La tabla generada se denomina `bank_marketing`.

Al finalizar esta etapa se realiza una consulta SQL para verificar la cantidad de registros almacenados.

### Etapa 4. Machine Learning

Módulo: `src/machine_learning/train_model.py`

Los datos se recuperan directamente desde SQLite mediante SQLAlchemy y Pandas.

Se separan las variables predictoras de la variable objetivo y se realiza una división estratificada en conjuntos de entrenamiento y prueba:

- Entrenamiento: 80 %.
- Prueba: 20 %.

La variable objetivo se transforma a formato binario:

- `yes` = 1.
- `no` = 0.

También se excluye la variable `duration` del conjunto de predictores porque representa la duración de la llamada telefónica. Esta información no está disponible antes de realizar el contacto y podría introducir fuga de información (*data leakage*) en el modelo.

#### Preprocesamiento

Se utiliza `ColumnTransformer` para aplicar transformaciones diferenciadas según el tipo de variable.

**Variables numéricas:**
- Imputación de valores faltantes mediante la mediana.
- Estandarización mediante `StandardScaler`.

**Variables categóricas:**
- Imputación de valores faltantes mediante la categoría más frecuente.
- Codificación mediante `OneHotEncoder`.

Estas transformaciones se integran en un `Pipeline` de Scikit-learn para asegurar que el preprocesamiento se ajuste únicamente con los datos de entrenamiento durante la validación cruzada.

#### Entrenamiento y optimización

Se entrenan dos modelos de clasificación:

1. Regresión Logística.
2. Random Forest.

Para ambos modelos se utiliza `GridSearchCV`, con validación cruzada estratificada de cinco particiones mediante `StratifiedKFold`.

La validación cruzada utiliza una semilla fija (`RANDOM_STATE=42`) y mezcla los datos antes de generar las particiones. Esto permite obtener divisiones reproducibles bajo las mismas condiciones.

La métrica utilizada para seleccionar los hiperparámetros es F1-Score, debido al desbalance existente entre las clases de la variable objetivo.

Una vez finalizada la optimización, ambos modelos se evalúan sobre el conjunto de prueba.

## 7. Resultados y evaluación

Los siguientes resultados corresponden a la ejecución del pipeline con Python 3.12.10 y la configuración de validación cruzada estratificada definida en el proyecto.

### Comparación de modelos

| **Métrica**                   | **Regresión Logística** | **Random Forest** |
| ----------------------------- | ----------------------- | ----------------- |
| Accuracy                      | 0.7691                  | **0.8591**        |
| Precision                     | 0.2759                  | **0.4172**        |
| Recall                        | **0.5992**              | 0.5142            |
| F1-Score                      | 0.3778                  | **0.4606**        |
| F1-Score (validación cruzada) | 0.3668                  | **0.4547**        |

### Mejores hiperparámetros

**Regresión Logística**

- `C`: 100
- `class_weight`: balanced

**Random Forest**

- `n_estimators`: 200
- `max_depth`: 20
- `min_samples_split`: 5
- `class_weight`: balanced

### Modelo seleccionado

Se selecciona **Random Forest** como modelo final, ya que obtuvo el mejor resultado en F1-Score sobre el conjunto de prueba.

Sus métricas principales fueron:

- Accuracy: 0.8591.
- Precision: 0.4172.
- Recall: 0.5142.
- F1-Score: 0.4606.

### Interpretación de los resultados

Random Forest presenta un mejor equilibrio entre Precision y Recall que la Regresión Logística, reflejado en su mayor F1-Score.

El Recall de 0.5142 indica que el modelo identifica aproximadamente el 51 % de los clientes que efectivamente aceptaron la oferta.

Por otro lado, la Precision de 0.4172 muestra que, entre los clientes clasificados como posibles aceptantes, aproximadamente el 42 % pertenece realmente a esa categoría.

Aunque Random Forest obtiene un Accuracy de 85.91 %, esta métrica debe interpretarse considerando el desbalance de clases. Por este motivo, la comparación también contempla Precision, Recall y F1-Score.

Los resultados representan una evaluación inicial de los modelos y ofrecen una base para futuras mejoras en el proceso de clasificación.

## 8. Instalación y configuración

### Requisitos previos

Para ejecutar el proyecto se necesita:

- Python 3.12.10.
- Git.
- Una conexión a Internet para descargar el conjunto de datos y las dependencias.

### 1. Clonar el repositorio

Clonar el repositorio desde GitHub:

```bash
git clone https://github.com/Debk21/Proyecto-final-DCII.git
```

Ingresar al directorio:

```bash
cd Proyecto-final-DCII
```

### 2. Crear el entorno virtual

En Windows PowerShell:

```powershell
py -3.12 -m venv .venv
```

Activar el entorno virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la ejecución del script de activación, utilizar:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Luego, volver a ejecutar el comando de activación.

En Linux o macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar las dependencias

Con el entorno virtual activado, ejecutar:

```bash
python -m pip install --upgrade pip
```

Instalar las bibliotecas necesarias:

```bash
pip install -r requirements.txt
```

### 4. Configurar las variables de entorno

Crear una copia del archivo de ejemplo `.env.example` y nombrarla `.env`.

En Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

En Linux o macOS:

```bash
cp .env.example .env
```

El archivo contiene la configuración del proyecto:

```env
PROJECT_NAME=bank-marketing-project
RANDOM_STATE=42
DATABASE_URL=sqlite:///database/bank_marketing.db
UCI_DATASET_ID=222
```

No se necesita configurar una API key para acceder al conjunto de datos de UCI.

El archivo `.env` es local y no debe publicarse en GitHub.

## 9. Ejecución del proyecto

Una vez instalado el entorno y configuradas las variables necesarias, ejecutar el pipeline completo desde el directorio principal del proyecto:

```bash
python -m src.main
```

Este comando ejecuta automáticamente las cuatro etapas en el siguiente orden:

1. Descarga de los datos.
2. Transformación y procesamiento.
3. Almacenamiento en SQLite.
4. Entrenamiento y evaluación de los modelos.

Al finalizar correctamente, se muestra el mensaje:

```text
Pipeline ejecutado correctamente.
```

La ejecución puede demorar algunos minutos debido al proceso de optimización de hiperparámetros mediante GridSearchCV.

## 10. Archivos generados

Después de ejecutar el pipeline se generan los siguientes archivos:

| Archivo | Descripción |
|---|---|
| `data/raw/bank_marketing.csv` | Datos originales descargados |
| `data/processed/bank_marketing_processed.csv` | Datos transformados |
| `database/bank_marketing.db` | Base de datos SQLite |
| `reports/metrics.json` | Métricas y mejores hiperparámetros de ambos modelos |
| `models/best_model.joblib` | Modelo final Random Forest |

Los archivos generados localmente están excluidos del control de versiones según las reglas definidas en `.gitignore`, con excepción de los reportes que se decida publicar.

## 11. Reproducibilidad

El proyecto está diseñado para ejecutar el flujo completo desde un único punto de entrada.

La ingesta automática permite obtener nuevamente los datos originales y las etapas posteriores generan los archivos procesados, la base de datos y los resultados del entrenamiento.

Se realizó una prueba de ejecución desde cero, utilizando un clon del repositorio, creando un nuevo entorno virtual e instalando las dependencias indicadas en `requirements.txt`.

También se ejecutó el entrenamiento dos veces consecutivas con los mismos datos y configuración. En ambas ejecuciones se obtuvieron los mismos hiperparámetros y métricas de evaluación.

Esta comprobación permite verificar la reproducibilidad de los resultados bajo las mismas condiciones de ejecución.

Para reproducir el proceso en otro equipo se deben seguir los pasos de instalación y configuración indicados en este documento.

## 12. Posibles mejoras futuras

Como líneas de trabajo futuras se identifican:

- Evaluar otros algoritmos de clasificación.
- Explorar técnicas adicionales para abordar el desbalance de clases.
- Incorporar nuevas métricas y visualizaciones para profundizar la evaluación.
- Analizar la importancia de las variables predictoras.
- Mejorar la optimización de hiperparámetros y los tiempos de entrenamiento.
- Incorporar pruebas automatizadas para validar cada etapa del pipeline.

## 13. Autoría

Proyecto desarrollado como trabajo integrador de Ciencia de Datos, con el objetivo de aplicar de manera práctica conceptos de ingesta, transformación, almacenamiento, análisis y Machine Learning en un flujo reproducible.

**Tecnologías principales:** Python, Polars, DuckDB, SQLite, SQLAlchemy y Scikit-learn.