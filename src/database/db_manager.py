import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
import polars as pl


# Obtener la ruta principal del proyecto
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Definir la ruta de los datos procesados
PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bank_marketing_processed.csv"
)

# Cargar las variables de entorno
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# Obtener la URL de conexion a la base de datos
DATABASE_URL = os.getenv("DATABASE_URL")


# Funcion para crear la conexion a la base de datos
def get_engine():
    """Crear el motor de conexion utilizando SQLAlchemy."""

    print("Conectando a la base de datos...")

    # Crear el motor de conexion
    engine = create_engine(DATABASE_URL)

    return engine


# Funcion para guardar los datos en la base de datos
def save_data_to_database(data, table_name="bank_marketing"):
    """Guardar un DataFrame de Polars en SQLite."""

    print("\nGuardando datos en la base de datos...")

    # Obtener el motor de conexion
    engine = get_engine()

    # Convertir los datos de Polars a Pandas
    data_pd = data.to_pandas()

    # Guardar los datos en la tabla de la base de datos
    data_pd.to_sql(
        table_name,
        con=engine,
        if_exists="replace",
        index=False
    )

    print(f"Datos guardados correctamente en la tabla: {table_name}")

    # Cerrar la conexion
    engine.dispose()


# Funcion para consultar la cantidad de registros almacenados
def check_database():
    """Consultar la cantidad de registros almacenados en la base de datos."""

    # Obtener el motor de conexion
    engine = get_engine()

    try:
        # Consultar la cantidad de registros
        with engine.connect() as connection:
            result = connection.exec_driver_sql(
                "SELECT COUNT(*) FROM bank_marketing"
            )
            total_records = result.scalar()

        print(f"\nCantidad de registros almacenados: {total_records}")

    finally:
        # Cerrar la conexion
        engine.dispose()


# Ejecutar el almacenamiento de los datos
if __name__ == "__main__":

    # Cargar los datos procesados
    print("Cargando datos procesados...")
    data = pl.read_csv(PROCESSED_DATA_PATH)

    # Guardar los datos en la base de datos
    save_data_to_database(data)

    # Verificar la cantidad de registros almacenados
    check_database()