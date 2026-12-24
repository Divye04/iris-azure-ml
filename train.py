from pathlib import Path
import shutil
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True, as_frame=True)
X.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
for version, trees in [(1, 50), (2, 100)]:
    model = RandomForestClassifier(n_estimators=trees, random_state=42)
    model.fit(Xtrain, ytrain)
    pred = model.predict(Xtest)
    print(f"Model v{version}: accuracy={accuracy_score(ytest, pred):.3f}")
    path = Path("outputs") / f"model-v{version}"
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.sklearn.save_model(
        model, str(path),
        signature=infer_signature(Xtrain, model.predict(Xtrain)),
        input_example=Xtrain.head(2),
        pip_requirements=["mlflow==2.17.2", "scikit-learn==1.5.2",
                          "pandas==2.2.3", "numpy==1.26.4"])
