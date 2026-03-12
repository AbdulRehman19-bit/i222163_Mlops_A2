import os
from datetime import datetime, timedelta

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import BranchPythonOperator, PythonOperator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


airflowHome = os.environ.get("AIRFLOW_HOME", os.path.expanduser("~/airflow"))
projectHome = os.path.expanduser("~/mlops_assignment")
dataHome = os.path.join(projectHome, "data")
artifactHome = os.path.join(projectHome, "artifacts")
os.makedirs(dataHome, exist_ok=True)
os.makedirs(artifactHome, exist_ok=True)

inputCsvPath = os.path.join(dataHome, "titanic.csv")
mlflowTrackingUri = "http://localhost:5000"
experimentName = "Titanic_Survival_Pipeline"
registeredModelName = "TitanicSurvivalModel"


defaultArgs = {
    "owner": "rafay",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}


def ingestData(**context):
    # Being validating the dataset file path.
    if not os.path.exists(inputCsvPath):
        raise AirflowException(
            f"Titanic dataset not being found at: {inputCsvPath}\n"
            f"Please placing your CSV file there and naming it titanic.csv"
        )

    dataFrame = pd.read_csv(inputCsvPath)

    # Being printing dataset shape.
    print(f"Dataset shape: {dataFrame.shape}")

    # Being logging missing values count.
    missingCounts = dataFrame.isnull().sum()
    print("Missing values count per column:")
    print(missingCounts)

    context["ti"].xcom_push(key="datasetPath", value=inputCsvPath)
    context["ti"].xcom_push(key="rowCount", value=int(dataFrame.shape[0]))
    context["ti"].xcom_push(key="columnCount", value=int(dataFrame.shape[1]))

    return inputCsvPath


def validateData(**context):
    ti = context["ti"]
    dagRun = context.get("dag_run")
    runConfig = dagRun.conf if dagRun and dagRun.conf else {}

    datasetPath = ti.xcom_pull(task_ids="dataIngestion", key="datasetPath")
    dataFrame = pd.read_csv(datasetPath)

    ageMissingPct = float(dataFrame["Age"].isnull().mean() * 100)
    embarkedMissingPct = float(dataFrame["Embarked"].isnull().mean() * 100)

    # Being printing validation statistics.
    print(f"Age missing percentage: {ageMissingPct:.2f}%")
    print(f"Embarked missing percentage: {embarkedMissingPct:.2f}%")

    # Being failing if business thresholds are being exceeded.
    if ageMissingPct > 30 or embarkedMissingPct > 30:
        raise AirflowException(
            f"Validation failed because missing values are being too high. "
            f"Age={ageMissingPct:.2f}%, Embarked={embarkedMissingPct:.2f}%"
        )

    enableRetryDemo = runConfig.get("enableRetryDemo", True)

    # Being intentionally failing the first try to demonstrate retries.
    if enableRetryDemo and ti.try_number == 1:
        raise AirflowException(
            "Intentional first-attempt validation failure is being triggered for retry demonstration."
        )

    ti.xcom_push(key="ageMissingPct", value=ageMissingPct)
    ti.xcom_push(key="embarkedMissingPct", value=embarkedMissingPct)

    return "Validation completed successfully."


def handleMissingValues(**context):
    ti = context["ti"]
    datasetPath = ti.xcom_pull(task_ids="dataIngestion", key="datasetPath")
    dataFrame = pd.read_csv(datasetPath)

    # Being imputing missing Age values with median.
    dataFrame["Age"] = dataFrame["Age"].fillna(dataFrame["Age"].median())

    # Being imputing missing Embarked values with mode.
    if dataFrame["Embarked"].mode().empty:
        dataFrame["Embarked"] = dataFrame["Embarked"].fillna("S")
    else:
        dataFrame["Embarked"] = dataFrame["Embarked"].fillna(dataFrame["Embarked"].mode()[0])

    cleanedPath = os.path.join(dataHome, "titanic_missingHandled.csv")
    dataFrame.to_csv(cleanedPath, index=False)

    ti.xcom_push(key="missingHandledPath", value=cleanedPath)
    print(f"Missing-value handled file saved at: {cleanedPath}")

    return cleanedPath


def engineerFeatures(**context):
    ti = context["ti"]
    datasetPath = ti.xcom_pull(task_ids="dataIngestion", key="datasetPath")
    dataFrame = pd.read_csv(datasetPath)

    # Being creating FamilySize and IsAlone features.
    dataFrame["FamilySize"] = dataFrame["SibSp"] + dataFrame["Parch"] + 1
    dataFrame["IsAlone"] = (dataFrame["FamilySize"] == 1).astype(int)

    featurePath = os.path.join(dataHome, "titanic_featureEngineered.csv")
    dataFrame[["PassengerId", "FamilySize", "IsAlone"]].to_csv(featurePath, index=False)

    ti.xcom_push(key="featurePath", value=featurePath)
    print(f"Feature-engineered file saved at: {featurePath}")

    return featurePath


def encodeData(**context):
    ti = context["ti"]

    missingHandledPath = ti.xcom_pull(task_ids="handleMissingValues", key="missingHandledPath")
    featurePath = ti.xcom_pull(task_ids="featureEngineering", key="featurePath")

    missingHandledFrame = pd.read_csv(missingHandledPath)
    featureFrame = pd.read_csv(featurePath)

    # Being merging parallel task outputs on PassengerId.
    dataFrame = missingHandledFrame.merge(featureFrame, on="PassengerId", how="left")

    # Being encoding categorical variables.
    dataFrame["Sex"] = dataFrame["Sex"].map({"male": 0, "female": 1})
    dataFrame["Embarked"] = dataFrame["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    # Being filling any rare mapping gaps defensively.
    dataFrame["Sex"] = dataFrame["Sex"].fillna(0).astype(int)
    dataFrame["Embarked"] = dataFrame["Embarked"].fillna(0).astype(int)

    # Being dropping irrelevant columns.
    dropColumns = ["Name", "Ticket", "Cabin"]
    existingDropColumns = [columnName for columnName in dropColumns if columnName in dataFrame.columns]
    dataFrame = dataFrame.drop(columns=existingDropColumns)

    encodedPath = os.path.join(dataHome, "titanic_encoded.csv")
    dataFrame.to_csv(encodedPath, index=False)

    ti.xcom_push(key="encodedPath", value=encodedPath)
    print(f"Encoded dataset saved at: {encodedPath}")

    return encodedPath


def trainModel(**context):
    ti = context["ti"]
    dagRun = context.get("dag_run")
    runConfig = dagRun.conf if dagRun and dagRun.conf else {}

    encodedPath = ti.xcom_pull(task_ids="dataEncoding", key="encodedPath")
    dataFrame = pd.read_csv(encodedPath)

    # Being preparing model inputs.
    targetColumn = "Survived"
    featureColumns = [columnName for columnName in dataFrame.columns if columnName != targetColumn]
    xData = dataFrame[featureColumns]
    yData = dataFrame[targetColumn]

    testSize = float(runConfig.get("testSize", 0.2))
    randomState = int(runConfig.get("randomState", 42))
    modelType = str(runConfig.get("modelType", "logistic_regression")).lower()
    nEstimators = int(runConfig.get("nEstimators", 50))
    maxDepth = runConfig.get("maxDepth", 4)
    maxDepth = int(maxDepth) if maxDepth is not None else None

    xTrain, xTest, yTrain, yTest = train_test_split(
        xData,
        yData,
        test_size=testSize,
        random_state=randomState,
        stratify=yData,
    )

    # Being selecting model based on DAG run configuration.
    if modelType == "logistic_regression":
        model = LogisticRegression(max_iter=1000, random_state=randomState)
        parameterDict = {
            "modelType": modelType,
            "maxIter": 1000,
            "randomState": randomState,
            "testSize": testSize,
        }
    else:
        model = RandomForestClassifier(
            n_estimators=nEstimators,
            max_depth=maxDepth,
            random_state=randomState,
        )
        parameterDict = {
            "modelType": "random_forest",
            "nEstimators": nEstimators,
            "maxDepth": maxDepth,
            "randomState": randomState,
            "testSize": testSize,
        }

    mlflow.set_tracking_uri(mlflowTrackingUri)
    mlflow.set_experiment(experimentName)

    with mlflow.start_run(run_name=f"{parameterDict['modelType']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
        runId = run.info.run_id

        # Being training the model.
        model.fit(xTrain, yTrain)

        # Being logging parameters and metadata to MLflow.
        mlflow.log_params(parameterDict)
        mlflow.log_param("datasetRows", int(dataFrame.shape[0]))
        mlflow.log_param("datasetColumns", int(dataFrame.shape[1]))
        mlflow.log_param("featureCount", int(len(featureColumns)))

        # Being saving split artifacts for downstream evaluation.
        xTestPath = os.path.join(artifactHome, f"xTest_{runId}.csv")
        yTestPath = os.path.join(artifactHome, f"yTest_{runId}.csv")
        modelPath = os.path.join(artifactHome, f"model_{runId}.joblib")

        xTest.to_csv(xTestPath, index=False)
        pd.DataFrame({"Survived": yTest}).to_csv(yTestPath, index=False)
        joblib.dump(model, modelPath)

        mlflow.log_artifact(xTestPath, artifact_path="evaluationData")
        mlflow.log_artifact(yTestPath, artifact_path="evaluationData")
        mlflow.log_artifact(modelPath, artifact_path="serializedModel")

        # Being logging the model artifact to MLflow.
        mlflow.sklearn.log_model(model, artifact_path="model")

        ti.xcom_push(key="runId", value=runId)
        ti.xcom_push(key="modelPath", value=modelPath)
        ti.xcom_push(key="xTestPath", value=xTestPath)
        ti.xcom_push(key="yTestPath", value=yTestPath)
        ti.xcom_push(key="modelType", value=parameterDict["modelType"])

        print(f"Training completed. Run ID: {runId}")
        print(f"Model artifact path: {modelPath}")

    return "Model training completed."


def evaluateModel(**context):
    ti = context["ti"]
    runId = ti.xcom_pull(task_ids="modelTraining", key="runId")
    modelPath = ti.xcom_pull(task_ids="modelTraining", key="modelPath")
    xTestPath = ti.xcom_pull(task_ids="modelTraining", key="xTestPath")
    yTestPath = ti.xcom_pull(task_ids="modelTraining", key="yTestPath")

    model = joblib.load(modelPath)
    xTest = pd.read_csv(xTestPath)
    yTest = pd.read_csv(yTestPath)["Survived"]

    # Being generating predictions and computing metrics.
    yPred = model.predict(xTest)

    accuracyValue = float(accuracy_score(yTest, yPred))
    precisionValue = float(precision_score(yTest, yPred, zero_division=0))
    recallValue = float(recall_score(yTest, yPred, zero_division=0))
    f1Value = float(f1_score(yTest, yPred, zero_division=0))

    print(f"Accuracy: {accuracyValue:.4f}")
    print(f"Precision: {precisionValue:.4f}")
    print(f"Recall: {recallValue:.4f}")
    print(f"F1-score: {f1Value:.4f}")

    mlflow.set_tracking_uri(mlflowTrackingUri)
    with mlflow.start_run(run_id=runId):
        # Being logging evaluation metrics to MLflow.
        mlflow.log_metric("accuracy", accuracyValue)
        mlflow.log_metric("precision", precisionValue)
        mlflow.log_metric("recall", recallValue)
        mlflow.log_metric("f1Score", f1Value)

    ti.xcom_push(key="accuracyValue", value=accuracyValue)
    ti.xcom_push(key="precisionValue", value=precisionValue)
    ti.xcom_push(key="recallValue", value=recallValue)
    ti.xcom_push(key="f1Value", value=f1Value)

    return accuracyValue


def decideBranch(**context):
    ti = context["ti"]
    accuracyValue = float(ti.xcom_pull(task_ids="modelEvaluation", key="accuracyValue"))

    print(f"Branching on accuracy value: {accuracyValue:.4f}")

    # Being selecting the next task based on accuracy threshold.
    if accuracyValue >= 0.80:
        return "registerModel"

    return "rejectModel"


def registerApprovedModel(**context):
    ti = context["ti"]
    runId = ti.xcom_pull(task_ids="modelTraining", key="runId")
    accuracyValue = float(ti.xcom_pull(task_ids="modelEvaluation", key="accuracyValue"))

    mlflow.set_tracking_uri(mlflowTrackingUri)
    modelUri = f"runs:/{runId}/model"

    # Being registering the approved model in MLflow Model Registry.
    registrationResult = mlflow.register_model(model_uri=modelUri, name=registeredModelName)

    with mlflow.start_run(run_id=runId):
        mlflow.log_param("registrationStatus", "approved")
        mlflow.log_param("registeredModelName", registeredModelName)
        mlflow.log_param("registeredModelVersion", registrationResult.version)

    print(
        f"Model registered successfully. "
        f"Name={registeredModelName}, Version={registrationResult.version}, Accuracy={accuracyValue:.4f}"
    )

    return f"Registered version: {registrationResult.version}"


def rejectLowAccuracyModel(**context):
    ti = context["ti"]
    runId = ti.xcom_pull(task_ids="modelTraining", key="runId")
    accuracyValue = float(ti.xcom_pull(task_ids="modelEvaluation", key="accuracyValue"))

    rejectionReason = f"Model accuracy is being below threshold. Accuracy={accuracyValue:.4f}, Threshold=0.8000"
    print(rejectionReason)

    mlflow.set_tracking_uri(mlflowTrackingUri)
    with mlflow.start_run(run_id=runId):
        # Being logging the rejection reason to MLflow.
        mlflow.log_param("registrationStatus", "rejected")
        mlflow.log_param("rejectionReason", rejectionReason)

    return rejectionReason


with DAG(
    dag_id="mlops_airflow_mlflow_pipeline",
    description="End-to-end Titanic survival ML pipeline using Airflow and MLflow",
    default_args=defaultArgs,
    start_date=datetime(2026, 3, 10),
    schedule_interval=None,
    catchup=False,
    tags=["mlops", "airflow", "mlflow", "titanic"],
) as dag:
    dataIngestion = PythonOperator(
        task_id="dataIngestion",
        python_callable=ingestData,
    )

    dataValidation = PythonOperator(
        task_id="dataValidation",
        python_callable=validateData,
        retries=1,
        retry_delay=timedelta(minutes=1),
    )

    handleMissingValuesTask = PythonOperator(
        task_id="handleMissingValues",
        python_callable=handleMissingValues,
    )

    featureEngineeringTask = PythonOperator(
        task_id="featureEngineering",
        python_callable=engineerFeatures,
    )

    dataEncoding = PythonOperator(
        task_id="dataEncoding",
        python_callable=encodeData,
    )

    modelTraining = PythonOperator(
        task_id="modelTraining",
        python_callable=trainModel,
    )

    modelEvaluation = PythonOperator(
        task_id="modelEvaluation",
        python_callable=evaluateModel,
    )

    branchingTask = BranchPythonOperator(
        task_id="branchingTask",
        python_callable=decideBranch,
    )

    registerModel = PythonOperator(
        task_id="registerModel",
        python_callable=registerApprovedModel,
    )

    rejectModel = PythonOperator(
        task_id="rejectModel",
        python_callable=rejectLowAccuracyModel,
    )

    dataIngestion >> dataValidation
    dataValidation >> [handleMissingValuesTask, featureEngineeringTask]
    [handleMissingValuesTask, featureEngineeringTask] >> dataEncoding
    dataEncoding >> modelTraining >> modelEvaluation >> branchingTask
    branchingTask >> [registerModel, rejectModel]