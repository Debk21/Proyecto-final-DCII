
import subprocess
import sys


# Funcion para ejecutar cada etapa del proyecto
def run_stage(module_name):
    """Ejecutar un modulo del proyecto."""

    print(f"\nEjecutando etapa: {module_name}", flush=True)

    subprocess.run(
        [sys.executable, "-m", module_name],
        check=True
    )


# Ejecutar el flujo completo del proyecto
if __name__ == "__main__":

    try:
        # Ejecutar la ingesta de datos
        run_stage("src.ingestion.download_data")

        # Ejecutar la transformacion de datos
        run_stage("src.transformation.transform_data")

        # Ejecutar el almacenamiento en la base de datos
        run_stage("src.database.db_manager")

        # Ejecutar el entrenamiento de los modelos
        run_stage("src.machine_learning.train_model")

        print("\nPipeline ejecutado correctamente.")

    except subprocess.CalledProcessError as error:
        print(f"\nError durante la ejecucion del pipeline: {error}")
        raise
