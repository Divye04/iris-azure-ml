# Iris Azure ML

A classroom machine-learning project that trains two versioned Random Forest classifiers on the built-in scikit-learn Iris dataset and exports each model in MLflow format. The project can be run locally or submitted as a command job to Azure Machine Learning.

## Project overview

The training script creates two models:

| Model | Random Forest trees | Output directory |
|---|---:|---|
| Version 1 | 50 | `outputs/model-v1/` |
| Version 2 | 100 | `outputs/model-v2/` |

Both models use the same 80/20 stratified train/test split with `random_state=42`. Training reports accuracy for each model and saves an MLflow model with an inferred signature and input example.

### Iris classes

| Value | Species |
|---:|---|
| 0 | Setosa |
| 1 | Versicolor |
| 2 | Virginica |

The model expects four numeric features:

- `sepal_length`
- `sepal_width`
- `petal_length`
- `petal_width`

## Repository contents

| File | Purpose |
|---|---|
| `train.py` | Loads the Iris dataset, trains both models, evaluates them, and exports MLflow models |
| `train-job.yml` | Azure ML command-job specification |
| `conda.yml` | Conda environment for Azure ML |
| `requirements.txt` | Python dependencies for local execution |
| `flowers.csv` | Example rows for prediction |
| `request.json` | Example Azure ML endpoint request body |

## Run locally

Python 3.11 is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py
```

On Windows, activate the virtual environment with:

```powershell
.venv\Scripts\activate
```

The script prints each model's test accuracy and writes the artifacts here:

```text
outputs/
├── model-v1/
└── model-v2/
```

Each directory is an MLflow model and can be loaded with `mlflow.sklearn.load_model`.

## Load a model locally

```python
import mlflow.sklearn
import pandas as pd

model = mlflow.sklearn.load_model("outputs/model-v2")

sample = pd.DataFrame([{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}])

prediction = model.predict(sample)
print(prediction)
```

## Run in Azure Machine Learning

### Prerequisites

- An Azure subscription
- An Azure Machine Learning workspace
- An Azure ML compute cluster named `iris-cpu`
- Azure CLI with the `ml` extension

Log in and select the workspace connection:

```bash
az login
az account set --subscription "<subscription-id>"
az extension add --name ml
az configure --defaults group=<resource-group> workspace=<workspace-name>
```

Create the compute cluster if it does not already exist:

```bash
az ml compute create \
  --name iris-cpu \
  --type amlcompute \
  --size Standard_DS3_v2 \
  --min-instances 0 \
  --max-instances 2
```

Submit the training job from the repository root:

```bash
az ml job create --file train-job.yml
```

Azure ML runs `python train.py` using `conda.yml`. Submitted job outputs can be viewed in the Azure ML Studio job overview.

## Example request data

`request.json` contains an example payload for an online or managed endpoint:

```json
{
  "input_data": {
    "columns": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    "index": [0, 1, 2],
    "data": [
      [5.1, 3.5, 1.4, 0.2],
      [7.0, 3.2, 4.7, 1.4],
      [6.3, 3.3, 6.0, 2.5]
    ]
  }
}
```

The accompanying `flowers.csv` file provides the same example observations in tabular form. Before deployment, package or register one of the generated model directories as an Azure ML model and configure an endpoint according to the chosen deployment type.

## Dependencies

- Python 3.11
- MLflow 2.17.2
- scikit-learn 1.5.2
- pandas 2.2.3
- NumPy 1.26.4
