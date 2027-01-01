"""Fonctions modulaires du pipeline ML (prédiction du churn), avec suivi MLflow."""

import os
import subprocess
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ------------------------------- Configuration ---------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 1
GENDER_CODES = {"Female": 0, "Male": 1}

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "churn-prediction"
RUN_ID_FILE = "last_run_id.txt"

ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
ES_INDEX = "mlflow-metrics"
# Nom MLflow -> nom dans l'index : "accuracy" est mesurée sur le jeu de test.
ES_METRIC_NAMES = {"accuracy": "test_accuracy"}
ES_PARAMS = ("n_estimators", "max_depth")


# --------------------------------- Pipeline ML ----------------------------------
def prepare_data(data_path="Churn_Modelling.csv"):
    """Charge le CSV, prétraite les données et les sépare en train/test.

    Retourne x_train_scaled, x_test_scaled, y_train, y_test.
    Sauvegarde aussi le scaler dans scaler.joblib.
    """
    encoder = LabelEncoder()
    data = pd.read_csv(data_path)

    # Colonnes inutiles pour la prédiction (nom et pays)
    data = data.drop(["Surname", "Geography"], axis=1)

    # Encodage de Gender (Female -> 0, Male -> 1)
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # Suppression des lignes avec valeurs manquantes
    data = data.dropna()

    # Caractéristiques (X) et cible (y)
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    # 80 % entraînement, 20 % test
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Normalisation (fit sur le train uniquement)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler pour une utilisation ultérieure
    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, max_depth=None):
    """Entraîne un RandomForest et retourne le modèle.

    Args:
        n_estimators: nombre d'arbres de la forêt.
        max_depth: profondeur maximale des arbres (None = illimitée).
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=RANDOM_STATE
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test et retourne l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def predict(features, model_path="model.joblib"):
    """Charge le modèle sauvegardé et prédit sur des données déjà normalisées."""
    model = joblib.load(model_path)
    return model.predict(features)


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge et retourne un modèle sauvegardé avec joblib."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def load_scaler(scaler_path="scaler.joblib"):
    """Charge le scaler sauvegardé par prepare_data."""
    scaler = joblib.load(scaler_path)
    print(f"Scaler loaded from {scaler_path}")
    return scaler


def predict_observation(model, scaler, features):
    """Prédit pour une observation décrite par un dictionnaire de features.

    Applique l'encodage de Gender et le scaler de l'entraînement, en remettant
    les colonnes dans l'ordre d'entraînement. Retourne 0 ou 1.
    """
    columns = list(scaler.feature_names_in_)
    missing = [name for name in columns if name not in features]
    if missing:
        raise ValueError(f"Features manquantes : {missing}")
    row = dict(features)
    if row.get("Gender") in GENDER_CODES:
        row["Gender"] = GENDER_CODES[row["Gender"]]
    x_new = scaler.transform(pd.DataFrame([row], columns=columns))
    return int(model.predict(x_new)[0])


# ------------------------------- Suivi MLflow -----------------------------------
def _setup_mlflow():
    """Configure MLflow à la demande (jamais à l'import)."""
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def _git_commit():
    """Retourne le hash court du commit courant, ou 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _feature_names(n_features):
    """Noms des features lus dans le scaler sauvegardé (sinon x0, x1, ...)."""
    try:
        names = list(joblib.load("scaler.joblib").feature_names_in_)
    except (OSError, AttributeError):
        names = []
    if len(names) != n_features:
        names = [f"x{i}" for i in range(n_features)]
    return names


def _read_run_id():
    """Retourne l'identifiant du dernier run d'entraînement (ou None)."""
    path = Path(RUN_ID_FILE)
    return path.read_text().strip() if path.exists() else None


def _save_confusion_matrix(y_true, y_pred, path):
    """Enregistre la matrice de confusion dans un fichier PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title("Matrice de confusion")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def track_training(model, x_train, params, run_name=None, y_train=None):
    """Ouvre un run MLflow et y enregistre paramètres, tags et modèle.

    Si y_train est fourni, enregistre aussi train_accuracy : son écart avec
    l'accuracy de test révèle le sur-apprentissage.

    Retourne l'identifiant du run, aussi écrit dans RUN_ID_FILE : l'évaluation
    pourra ainsi rouvrir ce même run, même depuis un autre processus.
    """
    import mlflow
    import mlflow.sklearn

    _setup_mlflow()
    example = pd.DataFrame(x_train[:5], columns=_feature_names(x_train.shape[1]))
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                **params,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "n_train_rows": len(x_train),
                "n_features": x_train.shape[1],
            }
        )
        mlflow.set_tags(
            {
                "author": os.environ.get("USER", "unknown"),
                "model_name": type(model).__name__,
                "git_commit": _git_commit(),
            }
        )
        if y_train is not None:
            train_accuracy = accuracy_score(y_train, model.predict(x_train))
            mlflow.log_metric("train_accuracy", float(train_accuracy))
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
    Path(RUN_ID_FILE).write_text(run.info.run_id)
    return run.info.run_id


def track_evaluation(model, x_test, y_test, run_id=None):
    """Calcule les métriques de classification et les enregistre dans MLflow.

    Rouvre le run d'entraînement (run_id, sinon celui de RUN_ID_FILE) pour
    réunir paramètres et métriques ; ouvre un nouveau run s'il n'y en a pas.
    Retourne le dictionnaire des métriques.
    """
    import mlflow

    _setup_mlflow()
    y_pred = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }
    if len(set(y_test)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    metrics = {name: float(value) for name, value in metrics.items()}

    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "classification_report.txt"
        report.write_text(classification_report(y_test, y_pred, zero_division=0))
        matrix = Path(folder) / "confusion_matrix.png"
        _save_confusion_matrix(y_test, y_pred, matrix)
        with mlflow.start_run(run_id=run_id or _read_run_id()):
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(report))
            mlflow.log_artifact(str(matrix))
    return metrics


# --------------------------- Monitoring Elasticsearch ----------------------------
@lru_cache(maxsize=1)
def _es_client():
    """Crée le client une seule fois (import local : absent de l'image Docker)."""
    from elasticsearch import Elasticsearch

    return Elasticsearch(ES_URL, request_timeout=10)


def build_run_document(run, experiment_name):
    """Convertit un run MLflow terminé en document pour l'index mlflow-metrics."""
    info = run.info
    if info.end_time is None:
        raise ValueError(f"Le run {info.run_id} n'est pas terminé.")
    params = dict(run.data.params)
    metrics = {name: float(value) for name, value in run.data.metrics.items()}
    document = {
        "@timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": info.run_id,
        "run_name": info.run_name,
        "experiment_id": info.experiment_id,
        "experiment_name": experiment_name,
        "status": info.status,
        "duration_seconds": (info.end_time - info.start_time) / 1000,
        "params": params,
        "metrics": metrics,
    }
    # Copies à plat : les champs tracés dans Kibana
    for name, value in metrics.items():
        document[f"metric_{ES_METRIC_NAMES.get(name, name)}"] = value
    for name in ES_PARAMS:
        if name in params:
            document[f"param_{name}"] = params[name]
    return document


def push_run_to_es(run_id):
    """Lit un run MLflow terminé et l'envoie dans Elasticsearch.

    Le run_id sert d'identifiant au document : un nouvel envoi du même run
    remplace le document au lieu de créer un doublon.
    """
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    run = mlflow.get_run(run_id)
    experiment = mlflow.get_experiment(run.info.experiment_id)
    document = build_run_document(run, experiment.name)

    client = _es_client()
    # Sans ce contrôle, Elasticsearch créerait l'index en devinant les types.
    if not client.indices.exists(index=ES_INDEX):
        raise RuntimeError(f"Index {ES_INDEX} absent : le créer avec son mapping.")
    client.index(index=ES_INDEX, id=run_id, document=document)
    return document
