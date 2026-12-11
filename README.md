# Customer Churn — End-to-End Machine Learning

A Python customer churn classification project using a scikit-learn preprocessing and Random Forest pipeline.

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
```bash
cd churnapp
python -m venv .venv
pip install -r requirements.txt
python generate_model.py
```
Activate the virtual environment first. Training writes a model artifact locally; use a disposable checkout if preserving existing artifacts.

## Evaluation and limitations
The script reports RMSE on training predictions before and after reloading, not held-out classification performance. Although a test split is created, this script does not evaluate it. Accuracy, precision, recall, ROC-AUC and leakage checks are useful next steps. A separate XGBoost artifact exists, but its training methodology was not inspected. Do not deserialize untrusted model artifacts. Runtime setup was not tested.

Author: [Lokesh Kanna Rajaram](https://github.com/Lokeshkanna7)
