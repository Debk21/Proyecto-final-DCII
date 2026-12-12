import os
import json
import joblib
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# Obtener la ruta principal del proyecto
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Cargar las variables de entorno
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# Obtener la URL de conexion a la base de datos
DATABASE_URL = os.getenv("DATABASE_URL")

# Obtener la semilla para reproducibilidad
RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))


# Funcion para crear la conexion a la base de datos
def get_engine():
    """Crear el motor de conexion utilizando SQLAlchemy."""

    engine = create_engine(DATABASE_URL)

    return engine


# Funcion para cargar los datos desde la base de datos
def load_data_from_database():
    """Cargar los datos almacenados en SQLite."""

    print("\nCargando datos desde la base de datos...")

    engine = get_engine()

    try:
        with engine.connect() as connection:
            data = pd.read_sql(
                "SELECT * FROM bank_marketing",
                con=connection
            )
    finally:
        engine.dispose()

    print(f"Datos cargados correctamente: {data.shape[0]} registros")

    return data


# Ejecutar el entrenamiento y la evaluacion
if __name__ == "__main__":

    # Cargar los datos desde SQLite
    data = load_data_from_database()

    # Ordenar los registros para garantizar una ejecucion reproducible
    data = data.sort_values(
        by=data.columns.tolist(),
        kind="mergesort"
    ).reset_index(drop=True)

    # Separar las variables predictoras y la variable objetivo
    # Excluir duration para evitar fuga de informacion
    X = data.drop(columns=["y", "duration"])
    y = data["y"].map({"yes": 1, "no": 0})

    # Verificar que la variable objetivo no tenga valores faltantes
    if y.isnull().any():
        raise ValueError("La variable objetivo contiene valores no validos.")

    # Dividir los datos en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Identificar las columnas numericas y categoricas
    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["str"]
    ).columns.tolist()

    # Crear el proceso de preparacion de variables numericas
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Crear el proceso de preparacion de variables categoricas
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Unir los procesos de preparacion de variables
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # Crear el pipeline de Regresion Logistica
    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Crear el pipeline de Random Forest
    random_forest_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            random_state=RANDOM_STATE
        ))
    ])

    # Definir las combinaciones de hiperparametros
    param_grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"]
    }

    # Definir las combinaciones de hiperparametros para Random Forest
    param_grid_rf = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 20],
        "classifier__min_samples_split": [2, 5],
        "classifier__class_weight": [None, "balanced"]
    }

    # Configurar la validacion cruzada estratificada y reproducible
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Configurar la busqueda de hiperparametros
    grid_search = GridSearchCV(
        estimator=model_pipeline,
        param_grid=param_grid,
        cv=cross_validation,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )

    # Configurar la busqueda de hiperparametros para Random Forest
    grid_search_rf = GridSearchCV(
        estimator=random_forest_pipeline,
        param_grid=param_grid_rf,
        cv=cross_validation,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )

    # Entrenar Regresion Logistica
    print("\nEntrenando Regresion Logistica...")
    grid_search.fit(X_train, y_train)

    # Entrenar Random Forest
    print("\nEntrenando Random Forest...")
    grid_search_rf.fit(X_train, y_train)

    # Mostrar los mejores hiperparametros de Regresion Logistica
    print("\nMejores hiperparametros de Regresion Logistica:")
    print(grid_search.best_params_)

    print("\nMejor puntuacion F1 en validacion cruzada:")
    print(grid_search.best_score_)

    # Mostrar los mejores hiperparametros de Random Forest
    print("\nMejores hiperparametros de Random Forest:")
    print(grid_search_rf.best_params_)

    print("\nMejor puntuacion F1 de Random Forest en validacion cruzada:")
    print(grid_search_rf.best_score_)

    # Obtener los mejores modelos encontrados
    best_model_lr = grid_search.best_estimator_
    best_model_rf = grid_search_rf.best_estimator_

    # Seleccionar Random Forest como modelo final
    best_model = best_model_rf

    # Realizar predicciones de Regresion Logistica
    y_pred_lr = best_model_lr.predict(X_test)

    # Realizar predicciones de Random Forest
    y_pred_rf = best_model_rf.predict(X_test)

    # Calcular las metricas de Regresion Logistica
    accuracy_lr = accuracy_score(y_test, y_pred_lr)
    precision_lr = precision_score(y_test, y_pred_lr)
    recall_lr = recall_score(y_test, y_pred_lr)
    f1_lr = f1_score(y_test, y_pred_lr)

    # Calcular las metricas de Random Forest
    accuracy_rf = accuracy_score(y_test, y_pred_rf)
    precision_rf = precision_score(y_test, y_pred_rf)
    recall_rf = recall_score(y_test, y_pred_rf)
    f1_rf = f1_score(y_test, y_pred_rf)

    # Mostrar las metricas de Regresion Logistica
    print("\nMetricas de Regresion Logistica:")
    print(f"Accuracy: {accuracy_lr:.4f}")
    print(f"Precision: {precision_lr:.4f}")
    print(f"Recall: {recall_lr:.4f}")
    print(f"F1-Score: {f1_lr:.4f}")

    print("\nMatriz de confusion de Regresion Logistica:")
    print(confusion_matrix(y_test, y_pred_lr))

    print("\nReporte de clasificacion de Regresion Logistica:")
    print(classification_report(y_test, y_pred_lr))

    # Mostrar las metricas de Random Forest
    print("\nMetricas de Random Forest:")
    print(f"Accuracy: {accuracy_rf:.4f}")
    print(f"Precision: {precision_rf:.4f}")
    print(f"Recall: {recall_rf:.4f}")
    print(f"F1-Score: {f1_rf:.4f}")

    print("\nMatriz de confusion de Random Forest:")
    print(confusion_matrix(y_test, y_pred_rf))

    print("\nReporte de clasificacion de Random Forest:")
    print(classification_report(y_test, y_pred_rf))

    # Mostrar las dimensiones de los datos de entrenamiento y prueba
    print("\nDimensiones de los datos de entrenamiento:")
    print(f"Entrenamiento: {X_train.shape}")
    print(f"Prueba: {X_test.shape}")

    # Organizar las metricas para su exportacion
    metrics = {
        "logistic_regression": {
            "accuracy": accuracy_lr,
            "precision": precision_lr,
            "recall": recall_lr,
            "f1_score": f1_lr,
            "best_cv_f1": grid_search.best_score_,
            "best_params": grid_search.best_params_
        },
        "random_forest": {
            "accuracy": accuracy_rf,
            "precision": precision_rf,
            "recall": recall_rf,
            "f1_score": f1_rf,
            "best_cv_f1": grid_search_rf.best_score_,
            "best_params": grid_search_rf.best_params_
        }
    }

    # Definir la ruta del archivo de resultados
    REPORTS_PATH = PROJECT_ROOT / "reports"
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    metrics_path = REPORTS_PATH / "metrics.json"

    # Guardar las metricas en formato JSON
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nMetricas de ambos modelos guardadas correctamente en:")
    print(metrics_path)

    # Definir la ruta donde se guardara el modelo final
    MODELS_PATH = PROJECT_ROOT / "models"
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_PATH / "best_model.joblib"

    # Guardar Random Forest como modelo final
    joblib.dump(best_model, model_path)

    print("\nModelo final (Random Forest) guardado correctamente en:")
    print(model_path)
