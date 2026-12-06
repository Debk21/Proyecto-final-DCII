import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from ucimlrepo import fetch_ucirepo


# Obtener la ruta principal del proyecto
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Cargar las variables de entorno
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# Obtener el identificador del conjunto de datos
DATASET_ID = int(os.getenv("UCI_DATASET_ID"))


# Funcion para descargar los datos
def download_dataset():
    """Descargar el conjunto de datos desde UCI."""

    print("Descargando datos desde UCI...")

    dataset = fetch_ucirepo(id=DATASET_ID)

    # Obtener las variables predictoras y la variable objetivo
    features = dataset.data.features
    target = dataset.data.targets

    # Unir los datos en un solo DataFrame
    data = pd.concat([features, target], axis=1)

    return data


    # Mostrar las primeras filas del conjunto de datos
    print("\nPrimeras filas del conjunto de datos:")
    print(data.head())

    # Mostrar las dimensiones del conjunto de datos
    print("\nDimensiones del conjunto de datos:")
    print(data.shape)

    # Mostrar los nombres de las columnas
    print("\nColumnas:")
    print(data.columns.tolist())


if __name__ == "__main__":
    data = download_dataset()

    # Definir la ruta donde se guardaran los datos originales
    RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank_marketing.csv"

    # Guardar los datos en formato CSV
    data.to_csv(RAW_DATA_PATH, index=False)

    print("\nDatos guardados correctamente en:")
    print(RAW_DATA_PATH)

    print("\nPrimeras filas del conjunto de datos:")
    print(data.head())

    print("\nDimensiones del conjunto de datos:")
    print(data.shape)

    print("\nColumnas:")
    print(data.columns.tolist())
