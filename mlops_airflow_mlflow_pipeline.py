import os
from datetime import datetime, timedelta

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator, BranchPythonOperator

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split


# -------------------------
# Project Paths
# -------------------------

BASE_DIR = os.path.expanduser("~/mlops_assignment")
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

DATA_FILE = os.path.join(DATA_DIR, "titanic.csv")

MLFLOW_URI = "http://localhost:5000"
EXPERIMENT = "Titanic_Pipeline"
MODEL_NAME = "TitanicSurvivalModel"


# -------------------------
# Airflow Default Settings
# -------------------------

default_args = {
    "owner": "abdulrehman",
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
    "email_on_failure": False,
    "email_on_retry": False,
}


# -------------------------
# Task 1 : Load Dataset
# -------------------------

def load_dataset(**context):

    if not os.path.exists(DATA_FILE):
        raise AirflowException(f"Dataset not found at {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    print("Dataset Shape:", df.shape)
    print("Missing Values:\n", df.isnull().sum())

    ti = context["ti"]
    ti.xcom_push(key="dataset_path", value=DATA_FILE)

    return DATA_FILE


# -------------------------
# Task 2 : Data Validation
# -------------------------

def check_dataset(**context):

    ti = context["ti"]
    path = ti.xcom_pull(task_ids="data_ingestion", key="dataset_path")

    df = pd.read_csv(path)

    age_missing = df["Age"].isnull().mean() * 100
    embark_missing = df["Embarked"].isnull().mean() * 100

    print(f"Age Missing %: {age_missing:.2f}")
    print(f"Embarked Missing %: {embark_missing:.2f}")

    if age_missing > 30 or embark_missing > 30:
        raise AirflowException("Too many missing values detected")

    if ti.try_number == 1:
        raise AirflowException("Intentional retry demonstration")

    return "Validation successful"


# -------------------------
# Task 3 : Handle Missing Values
# -------------------------

def clean_missing_values(**context):

    ti = context["ti"]
    dataset_path = ti.xcom_pull(task_ids="data_ingestion", key="dataset_path")

    df = pd.read_csv(dataset_path)

    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    output = os.path.join(DATA_DIR, "cleaned_titanic.csv")
    df.to_csv(output, index=False)

    ti.xcom_push(key="clean_path", value=output)

    return output


# -------------------------
# Task 4 : Feature Engineering
# -------------------------

def create_features(**context):

    ti = context["ti"]
    dataset_path = ti.xcom_pull(task_ids="data_ingestion", key="dataset_path")

    df = pd.read_csv(dataset_path)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    feature_file = os.path.join(DATA_DIR, "engineered_features.csv")
    df[["PassengerId", "FamilySize", "IsAlone"]].to_csv(feature_file, index=False)

    ti.xcom_push(key="feature_path", value=feature_file)

    return feature_file


# -------------------------
# Task 5 : Encode Data
# -------------------------

def encode_features(**context):

    ti = context["ti"]

    clean_path = ti.xcom_pull(task_ids="missing_value_handler", key="clean_path")
    feature_path = ti.xcom_pull(task_ids="feature_engineering", key="feature_path")

    df = pd.read_csv(clean_path)
    features = pd.read_csv(feature_path)

    df = df.merge(features, on="PassengerId", how="left")

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1}).fillna(0)
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2}).fillna(0)

    drop_cols = ["Name", "Ticket", "Cabin"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    encoded_path = os.path.join(DATA_DIR, "encoded_data.csv")
    df.to_csv(encoded_path, index=False)

    ti.xcom_push(key="encoded_path", value=encoded_path)

    return encoded_path


# -------------------------
# Task 6 : Model Training
# -------------------------

def train_model(**context):

    ti = context["ti"]
    encoded_path = ti.xcom_pull(task_ids="data_encoding", key="encoded_path")

    df = pd.read_csv(encoded_path)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run():

        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)

        model_path = os.path.join(ARTIFACT_DIR, "model.joblib")
        joblib.dump(model, model_path)

        mlflow.sklearn.log_model(model, "model")

        ti.xcom_push(key="accuracy", value=acc)
        ti.xcom_push(key="model_path", value=model_path)

        return acc


# -------------------------
# Task 7 : Evaluate Branch
# -------------------------

def choose_branch(**context):

    ti = context["ti"]
    accuracy = ti.xcom_pull(task_ids="model_training", key="accuracy")

    if accuracy >= 0.80:
        return "register_model"

    return "reject_model"


# -------------------------
# Task 8 : Register Model
# -------------------------

def register_model(**context):

    ti = context["ti"]

    model_uri = "runs:/latest/model"

    mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

    print("Model successfully registered")


# -------------------------
# Task 9 : Reject Model
# -------------------------

def reject_model(**context):

    ti = context["ti"]
    accuracy = ti.xcom_pull(task_ids="model_training", key="accuracy")

    print(f"Model rejected due to low accuracy: {accuracy}")


# -------------------------
# DAG Definition
# -------------------------

with DAG(
    dag_id="titanic_mlops_pipeline",
    start_date=datetime(2026, 3, 10),
    schedule_interval=None,
    catchup=False,
    default_args=default_args,
    tags=["mlops", "airflow"],
) as dag:

    data_ingestion = PythonOperator(
        task_id="data_ingestion",
        python_callable=load_dataset
    )

    data_validation = PythonOperator(
        task_id="data_validation",
        python_callable=check_dataset
    )

    missing_value_handler = PythonOperator(
        task_id="missing_value_handler",
        python_callable=clean_missing_values
    )

    feature_engineering = PythonOperator(
        task_id="feature_engineering",
        python_callable=create_features
    )

    data_encoding = PythonOperator(
        task_id="data_encoding",
        python_callable=encode_features
    )

    model_training = PythonOperator(
        task_id="model_training",
        python_callable=train_model
    )

    branch = BranchPythonOperator(
        task_id="model_decision",
        python_callable=choose_branch
    )

    register_model = PythonOperator(
        task_id="register_model",
        python_callable=register_model
    )

    reject_model = PythonOperator(
        task_id="reject_model",
        python_callable=reject_model
    )

    data_ingestion >> data_validation
    data_validation >> [missing_value_handler, feature_engineering]
    [missing_value_handler, feature_engineering] >> data_encoding
    data_encoding >> model_training >> branch
    branch >> [register_model, reject_model]
