# Customer Churn — End-to-End Machine Learning

A Python customer churn classification project using a scikit-learn preprocessing and Random Forest pipeline.

## FastAPI contract

Training uses 100 trees and seed 42. The request supplies derived features separately, so test feature order and ratio definitions before comparing predictions.

| Method and route | Input | Response |
|---|---|---|
| GET / | None | JSON with Name and Model |
| POST /predict | JSON feature row below | Object with a prediction field if inference and serialization succeed |

```json
{"CreditScore":600,"Age":40,"Balance":2000,"NumOfProducts":2,"EstimatedSalary":50000,"Gender":"Female","Age_Balance_Ratio":0.02,"Credit_Age_Ratio":15,"Balance_Products_Ratio":1000}
```

This synthetic example illustrates field types. Confirm ratio definitions against training before use. Neither handler requires authentication. Invalid request shapes normally return HTTP 422. The handler has no custom inference error mapping.

The API reads `random_forest_model_v1.pkl` relative to the working directory **at import time**. The Dockerfile moves it to a different filename. Rebuild a trusted artifact before running `python -m uvicorn app.main:app --host 127.0.0.1` from churnapp with FastAPI and Uvicorn installed. Avoid public exposure.

## Architecture

```mermaid
flowchart TD
 A[Churn Modelling CSV] --> B[Salary category stratification]
 B --> C[80 20 split]
 C --> D[Training features]
 D --> E[Numeric imputation and scaling]
 D --> F[Categorical imputation and encoding]
 E --> G[ColumnTransformer]
 F --> G
 G --> H[Random Forest classifier]
 H --> I[Joblib model artifact]
 I --> J[Reload and training predictions]
```

## Implementation
The training script splits records by estimated salary category using seed 42, removes customer ID and surname, and builds a pipeline with median imputation, standard scaling, most-frequent categorical imputation and one-hot encoding. The Random Forest uses 100 estimators. The target is Exited.

| File | Purpose |
| --- | --- |
| churnapp/generate_model.py | Training and serialization |
| churnapp/Churn_Modelling.csv | Input dataset |
| churnapp/app | Application files |
| churnapp/dockerfile | Container configuration |
| churnapp/requirements.txt | Dependencies |
| churnapp/commands.md | Existing commands |

## Setup

Review the dataset and model source before execution. Use a disposable environment.
```bash
cd churnapp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_model.py
```
Training writes a model artifact locally; use a disposable checkout if preserving existing artifacts.

## Evaluation and limitations
The script reports RMSE on training predictions before and after reloading, not held-out classification performance. Although a test split is created, this script does not evaluate it. Accuracy, precision, recall, ROC-AUC and leakage checks are useful next steps. A separate XGBoost artifact exists, but its training methodology was not inspected. Do not deserialize untrusted model artifacts. Runtime setup was not tested.

[Lokesh Kanna Rajaram](https://github.com/Lokeshkanna7) · [LinkedIn](https://www.linkedin.com/in/lokeshkannarajaram/) · [Portfolio](https://lokeshkanna7.github.io/Lokesh-kanna-rajaram/)
