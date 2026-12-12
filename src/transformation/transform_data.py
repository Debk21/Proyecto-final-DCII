from pathlib import Path
import duckdb
import polars as pl

# Obtener la ruta principal del proyecto
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Definir las rutas de los archivos de datos
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank_marketing.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bank_marketing_processed.csv"

# Funcion para cargar los datos originales
def load_raw_data():
    """Cargar los datos originales utilizando Polars."""

    print("Cargando datos originales...")

    data = pl.read_csv(RAW_DATA_PATH)

    return data

# Funcion para revisar la calidad de los datos
def inspect_data(data):
    """Mostrar informacion general del conjunto de datos."""

    print("\nDimensiones de los datos:")
    print(data.shape)

    print("\nTipos de datos:")
    print(data.schema)

    print("\nValores faltantes por columna:")
    print(data.null_count())

# Funcion para transformar los datos utilizando DuckDB
def transform_with_duckdb(data):
    """Realizar consultas SQL sobre los datos"""

    print("\nTransformando datos con DuckDB...")

    # Crear una conexion a DuckDB en memoria
    connection = duckdb.connect()

    # Registrar el DataFrame de Polars para consultarlo desde DuckDB    
    connection.register('bank_marketing', data)

    # Consultar la cantidad de registros, eliminar duplicados y ordenar los datos
    transformed_data = connection.sql("""
        SELECT DISTINCT *
        FROM bank_marketing
        ORDER BY ALL
    """).pl()

    # Cerrar la conexion
    connection.close()

    return transformed_data

# Funcion para guardar los datos transformados
def save_processed_data(data):
    """Guardar los datos transformados en formato CSV."""

    print("\nGuardando datos transformados...")

    # Guardar los datos en la carpeta de datos procesados
    data.write_csv(PROCESSED_DATA_PATH)


    print("\nDatos procesados guardados correctamente")
    print(PROCESSED_DATA_PATH)

# Ejecutar la revision y transformacion de los datos
if __name__ == "__main__":

    # Cargar los datos originales
    data = load_raw_data()

    # Revisar la calidad de los datos
    inspect_data(data)

    # Transformar los datos utilizando DuckDB
    transformed_data = transform_with_duckdb(data)

    # Mostrar las dimensiones despues de la transformacion
    print("\nDimensiones despues de la transformacion:")
    print(transformed_data.shape)

    # Guardar los datos transformados
    save_processed_data(transformed_data)
    
