#
# En este dataset se desea pronosticar el precio de vhiculos usados. El dataset
# original contiene las siguientes columnas:
#
# - Car_Name: Nombre del vehiculo.
# - Year: Año de fabricación.
# - Selling_Price: Precio de venta.
# - Present_Price: Precio actual.
# - Driven_Kms: Kilometraje recorrido.
# - Fuel_type: Tipo de combustible.
# - Selling_Type: Tipo de vendedor.
# - Transmission: Tipo de transmisión.
# - Owner: Número de propietarios.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# pronostico están descritos a continuación.
#
#
# Paso 1.
# Preprocese los datos.
# - Cree la columna 'Age' a partir de la columna 'Year'.
#   Asuma que el año actual es 2021.
# - Elimine las columnas 'Year' y 'Car_Name'.
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Escala las variables numéricas al intervalo [0, 1].
# - Selecciona las K mejores entradas.
# - Ajusta un modelo de regresion lineal.
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use el error medio absoluto
# para medir el desempeño modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas r2, error cuadratico medio, y error absoluto medio
# para los conjuntos de entrenamiento y prueba. Guardelas en el archivo
# files/output/metrics.json. Cada fila del archivo es un diccionario con
# las metricas de un modelo. Este diccionario tiene un campo para indicar
# si es el conjunto de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'metrics', 'dataset': 'train', 'r2': 0.8, 'mse': 0.7, 'mad': 0.9}
# {'type': 'metrics', 'dataset': 'test', 'r2': 0.7, 'mse': 0.6, 'mad': 0.8}
#
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, median_absolute_error

import pickle
import zipfile
import gzip
import json
import os
import pandas as pd
from typing import Tuple, Dict, Any, List


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocesa el DataFrame de vehículos:
    - Añade la columna 'Age' = 2021 - Year
    - Elimina 'Year' y 'Car_Name'
    - Elimina filas con valores faltantes
    """
    df = df.copy()
    df['Age'] = 2021 - df['Year']
    df = df.drop(columns=['Year', 'Car_Name'])
    df = df.dropna()
    return df


def crear_pipeline() -> Pipeline:
    """
    Construye y devuelve el pipeline completo de procesamiento y modelo.
    Pasos: one-hot para categóricas, MinMax para numéricas, SelectKBest, LinearRegression.
    """
    categoricas = ["Fuel_Type", "Selling_type", "Transmission"]
    numericas = ["Selling_Price", "Driven_kms", "Age", "Owner"]

    preprocesador = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categoricas),
            ('scaler', MinMaxScaler(), numericas)
        ],
        remainder='passthrough'
    )

    selector = SelectKBest(score_func=f_regression)

    pipeline = Pipeline(steps=[
        ('preprocesador', preprocesador),
        ('selector', selector),
        ('regresor', LinearRegression())
    ])

    return pipeline


def optimizar_hiperparametros(modelo: Pipeline, cv_splits: int,
                              x_train: pd.DataFrame, y_train: pd.Series,
                              scoring: str) -> GridSearchCV:
    """
    Ejecuta GridSearchCV para optimizar 'selector__k' y retorna el GridSearchCV ajustado.
    """
    gs = GridSearchCV(
        estimator=modelo,
        param_grid={"selector__k": range(1, 13)},
        cv=cv_splits,
        refit=True,
        scoring=scoring
    )
    gs.fit(x_train, y_train)
    return gs


def calcular_metricas(modelo: Any,
                      x_train: pd.DataFrame, y_train: pd.Series,
                      x_test: pd.DataFrame, y_test: pd.Series
                      ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Calcula r2, mse y mad para entrenamiento y prueba. Devuelve dos diccionarios.
    """
    y_train_pred = modelo.predict(x_train)
    y_test_pred = modelo.predict(x_test)

    train_metrics = {
        'type': 'metrics',
        'dataset': 'train',
        'r2': r2_score(y_train, y_train_pred),
        'mse': mean_squared_error(y_train, y_train_pred),
        'mad': median_absolute_error(y_train, y_train_pred)
    }

    test_metrics = {
        'type': 'metrics',
        'dataset': 'test',
        'r2': r2_score(y_test, y_test_pred),
        'mse': mean_squared_error(y_test, y_test_pred),
        'mad': median_absolute_error(y_test, y_test_pred)
    }

    return train_metrics, test_metrics


def guardar_modelo(modelo: Any, path: str = 'files/models/model.pkl.gz') -> None:
    """
    Serializa y comprime el modelo en path usando pickle + gzip.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, 'wb') as f:
        pickle.dump(modelo, f)


def guardar_metricas(metricas: List[Dict[str, Any]], path: str = 'files/output/metrics.json') -> None:
    """
    Guarda una lista de diccionarios como JSON Lines en path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for m in metricas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")


# Carga de datos desde los ZIPs entregados
with zipfile.ZipFile('files/input/test_data.csv.zip', 'r') as zf:
    with zf.open('test_data.csv') as f:
        df_prueba = pd.read_csv(f)

with zipfile.ZipFile('files/input/train_data.csv.zip', 'r') as zf:
    with zf.open('train_data.csv') as f:
        df_entrenamiento = pd.read_csv(f)


if __name__ == '__main__':
    print("Inicio: limpieza de datos")
    df_prueba = limpiar_datos(df_prueba)
    df_entrenamiento = limpiar_datos(df_entrenamiento)

    x_entrenamiento = df_entrenamiento.drop('Present_Price', axis=1)
    y_entrenamiento = df_entrenamiento['Present_Price']

    x_prueba = df_prueba.drop('Present_Price', axis=1)
    y_prueba = df_prueba['Present_Price']

    print("Construyendo pipeline")
    pipeline = crear_pipeline()

    print("Optimización de hiperparámetros (GridSearchCV)")
    pipeline_opt = optimizar_hiperparametros(pipeline, cv_splits=10,
                                            x_train=x_entrenamiento, y_train=y_entrenamiento,
                                            scoring='neg_mean_absolute_error')

    print("Guardando modelo en files/models/model.pkl.gz")
    guardar_modelo(pipeline_opt)

    print("Calculando métricas")
    met_train, met_test = calcular_metricas(pipeline_opt, x_entrenamiento, y_entrenamiento, x_prueba, y_prueba)

    print("Guardando métricas en files/output/metrics.json")
    guardar_metricas([met_train, met_test])

    print("Proceso finalizado.")