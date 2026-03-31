import dagshub
import mlflow
import mlflow.sklearn

import pandas as pd
import numpy as np
import warnings
import sys

from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# 🔥 DAGsHub connection (CORRECT)
import mlflow

mlflow.set_tracking_uri("https://dagshub.com/ranjitpawar7271/mlflow-project.mlflow")
mlflow.set_experiment("mlflow-wine-experiment")

mlflow.set_experiment("mlflow-wine-experiment")


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":

    # Load dataset
    csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    data = pd.read_csv(csv_url, sep=";")

    # Split data
    train, test = train_test_split(data, random_state=42)

    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)

    train_y = train["quality"]
    test_y = test["quality"]

    # Parameters
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    # MLflow run
    with mlflow.start_run():

        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
        lr.fit(train_x, train_y)

        pred = lr.predict(test_x)

        rmse, mae, r2 = eval_metrics(test_y, pred)

        print("RMSE:", rmse)
        print("MAE:", mae)
        print("R2:", r2)

        # Logging
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        mlflow.sklearn.log_model(lr, "model")