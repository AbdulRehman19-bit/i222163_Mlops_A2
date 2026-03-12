Project Overview

This project develops a complete Machine Learning pipeline using Apache Airflow for orchestrating workflow tasks and MLflow for tracking experiments and managing model versions.

The goal of the pipeline is to predict passenger survival in the Titanic disaster using the Titanic dataset.

In this system, Airflow coordinates the execution of each pipeline stage, while MLflow stores experiment details such as parameters, performance metrics, and trained model versions.

Technologies Used

The following technologies and libraries were utilized to build the project:

Python

Apache Airflow

MLflow

Pandas

NumPy

Scikit-learn

Dataset

The pipeline uses the Titanic dataset, which contains various attributes describing passengers aboard the Titanic. These features include:

Passenger class

Gender

Age

Number of siblings or spouses onboard

Number of parents or children onboard

Ticket details

Fare amount

Port of embarkation

Dataset Details

Total Rows: 891

Total Columns: 11

The target variable in the dataset is Survived, which indicates whether a passenger survived the disaster.

Pipeline Architecture

The machine learning workflow is implemented through an Airflow Directed Acyclic Graph (DAG) consisting of several sequential and parallel tasks.

Data Ingestion

This stage loads the Titanic dataset and displays the dataset dimensions.

Data Validation

This step checks the proportion of missing values in important columns and demonstrates Airflow’s retry mechanism.

Handling Missing Values

Missing values in the Age and Embarked columns are filled using appropriate statistical methods.

Feature Engineering

Additional features are created to improve model performance, including:

FamilySize

IsAlone

Data Encoding

Categorical variables such as Sex and Embarked are converted into numerical values suitable for machine learning algorithms.

Model Training

Machine learning models are trained and the experiment parameters are logged into MLflow.

Model Evaluation

The trained models are assessed using several performance metrics, including:

Accuracy

Precision

Recall

F1 Score

Branching Logic

A decision step determines whether the model should be accepted or rejected based on its accuracy.

Accuracy ≥ 0.80 → Model is registered

Accuracy < 0.80 → Model is rejected

Model Registration

Models that meet the required accuracy threshold are stored in the MLflow Model Registry.

Experiment Tracking with MLflow

MLflow is integrated into the pipeline to record important experiment details, including:

Model parameters

Dataset information

Training metrics

Model artifacts

Multiple experiments were executed using different algorithms and hyperparameter settings.

Example Logged Parameters

modelType

nEstimators

maxDepth

randomState

Experiment Results
Run	Model	Key Parameters	Accuracy	Result
Run 1	Random Forest	nEstimators = 100, maxDepth = 5	0.8044	Approved
Run 2	Random Forest	nEstimators = 50, maxDepth = 4	0.7989	Rejected
Run 3	Logistic Regression	maxIter = 1000	0.8044	Approved

Among the tested models, the Random Forest model with 100 estimators achieved the best performance and was selected as the final model.

Running the Project
Start Airflow
airflow webserver
airflow scheduler

The Airflow interface will be available at:

http://localhost:8080
Start MLflow
mlflow server

The MLflow dashboard will be accessible at:

http://localhost:5000

The pipeline can then be executed by triggering the DAG from the Airflow UI.

Project Structure
A2
│
├── titanic/
│   └── titanic.csv
│
├── requirements.txt
├── readme.md
├── i222163-Mlops-A2-Report.pdf
├── .gitignore
Key Learning Outcomes

This project highlights several important MLOps concepts, including:

Workflow orchestration using Apache Airflow

Experiment tracking with MLflow

Parallel task execution in DAGs

Automated model approval through branching logic

Retry mechanisms to improve pipeline reliability

Author

Abdul Rehman
MLOps Assignment – Titanic Survival Pipeline