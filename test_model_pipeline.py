
import mlflow
import numpy as np
import pandas as pd
import pytest

import model_pipeline
from model_pipeline import (
    evaluate_model,
    load_model,
    load_scaler,
    predict,
    predict_observation,
    prepare_data,
    push_run_to_es,
    save_model,
    track_evaluation,
    track_training,
    train_model,
)


def make_dataframe(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Test"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 80, n),
            "Balance": rng.uniform(0, 200000, n),
            "Exited": rng.integers(0, 2, n),
        }
    )


@pytest.fixture
def churn_csv(tmp_path):
    """Écrit le faux CSV dans un dossier temporaire et retourne son chemin."""
    path = tmp_path / "churn.csv"
    make_dataframe().to_csv(path, index=False)
    return str(path)


@pytest.fixture
def prepared(churn_csv, tmp_path, monkeypatch):
    """Données préparées (travail dans le dossier temporaire)."""
    monkeypatch.chdir(tmp_path)
    return prepare_data(churn_csv)


@pytest.fixture
def trained_model(prepared):
    """Modèle entraîné sur les données préparées."""
    x_train, _, y_train, _ = prepared
    return train_model(x_train, y_train)


# ------------------------------ prepare_data -----------------------------------
def test_prepare_data_split_sizes(prepared):
    x_train, x_test, y_train, y_test = prepared
    assert len(x_train) == len(y_train) == 48
    assert len(x_test) == len(y_test) == 12


def test_prepare_data_features_are_scaled(prepared):
    x_train, _, _, _ = prepared
    assert abs(x_train.mean()) < 1e-6


def test_prepare_data_drops_useless_columns(prepared):
    x_train, _, _, _ = prepared
    # CreditScore, Gender, Age, Balance : Surname, Geography, ids et cible retirés
    assert x_train.shape[1] == 4


def test_prepare_data_saves_scaler(prepared, tmp_path):
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_removes_missing_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = make_dataframe()
    df.loc[0, "Age"] = np.nan
    path = tmp_path / "missing.csv"
    df.to_csv(path, index=False)
    x_train, x_test, _, _ = prepare_data(str(path))
    assert len(x_train) + len(x_test) == 59


# ------------------------------ train_model ------------------------------------
def test_train_model_returns_configured_model(trained_model):
    assert trained_model.n_estimators == 100


def test_train_model_can_predict(trained_model, prepared):
    _, x_test, _, _ = prepared
    assert len(trained_model.predict(x_test)) == len(x_test)


# ----------------------------- evaluate_model ----------------------------------
def test_evaluate_model_returns_accuracy_between_0_and_1(trained_model, prepared):
    _, x_test, _, y_test = prepared
    accuracy = evaluate_model(trained_model, x_test, y_test)
    assert 0.0 <= accuracy <= 1.0


def test_evaluate_model_perfect_predictions_give_1():
    class PerfectModel:
        def predict(self, x):
            return [0, 1, 1, 0]

    assert evaluate_model(PerfectModel(), [[0], [1], [2], [3]], [0, 1, 1, 0]) == 1.0


# ------------------------------- save_model ------------------------------------
def test_save_model_creates_file(trained_model, tmp_path):
    path = tmp_path / "model.joblib"
    save_model(trained_model, str(path))
    assert path.exists()


# ------------------------------- load_model ------------------------------------
def test_load_model_restores_same_predictions(trained_model, prepared, tmp_path):
    _, x_test, _, _ = prepared
    path = str(tmp_path / "model.joblib")
    save_model(trained_model, path)
    loaded = load_model(path)
    assert (loaded.predict(x_test) == trained_model.predict(x_test)).all()


def test_load_model_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))


# --------------------------------- predict -------------------------------------
def test_predict_returns_one_label_per_row(trained_model, prepared, tmp_path):
    _, x_test, _, _ = prepared
    path = str(tmp_path / "model.joblib")
    save_model(trained_model, path)
    predictions = predict(x_test, path)
    assert len(predictions) == len(x_test)
    assert set(predictions) <= {0, 1}

def test_prepare_data_missing_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_data(str(tmp_path / "absent.csv"))


def test_train_model_inconsistent_sizes_raises(prepared):
    x_train, _, y_train, _ = prepared
    with pytest.raises(ValueError):
        train_model(x_train[:10], y_train)


def test_evaluate_model_all_wrong_predictions_give_0():
    class WrongModel:
        def predict(self, x):
            return [1, 0, 0, 1]

    assert evaluate_model(WrongModel(), [[0], [1], [2], [3]], [0, 1, 1, 0]) == 0.0


def test_save_model_invalid_directory_raises(trained_model, tmp_path):
    with pytest.raises(FileNotFoundError):
        save_model(trained_model, str(tmp_path / "dossier_absent" / "model.joblib"))


def test_predict_single_row(trained_model, prepared, tmp_path):
    _, x_test, _, _ = prepared
    path = str(tmp_path / "model.joblib")
    save_model(trained_model, path)
    assert len(predict(x_test[:1], path)) == 1


def test_predict_missing_model_raises(prepared, tmp_path):
    _, x_test, _, _ = prepared
    with pytest.raises(FileNotFoundError):
        predict(x_test, str(tmp_path / "absent.joblib"))

# ------------------------------ load_scaler ------------------------------------
@pytest.fixture
def scaler(prepared, tmp_path):
    """Scaler sauvegardé par prepare_data."""
    return load_scaler(str(tmp_path / "scaler.joblib"))


def test_load_scaler_returns_fitted_scaler(scaler):
    assert scaler.n_features_in_ == 4


def test_load_scaler_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_scaler(str(tmp_path / "absent.joblib"))


# --------------------------- predict_observation -------------------------------
VALID_CUSTOMER = {"CreditScore": 600, "Gender": "Female", "Age": 40, "Balance": 5e4}


def test_predict_observation_returns_0_or_1(trained_model, scaler):
    assert predict_observation(trained_model, scaler, VALID_CUSTOMER) in (0, 1)


def test_predict_observation_encodes_gender(trained_model, scaler):
    as_text = predict_observation(trained_model, scaler, VALID_CUSTOMER)
    as_code = predict_observation(
        trained_model, scaler, {**VALID_CUSTOMER, "Gender": 0}
    )
    assert as_text == as_code


def test_predict_observation_missing_feature_raises(trained_model, scaler):
    incomplete = {k: v for k, v in VALID_CUSTOMER.items() if k != "Age"}
    with pytest.raises(ValueError):
        predict_observation(trained_model, scaler, incomplete)


def test_predict_observation_invalid_gender_raises(trained_model, scaler):
    with pytest.raises(ValueError):
        predict_observation(
            trained_model, scaler, {**VALID_CUSTOMER, "Gender": "Inconnu"}
        )


# ------------------------ train_model : hyperparamètres ------------------------
def test_train_model_custom_hyperparameters(prepared):
    x_train, _, y_train, _ = prepared
    model = train_model(x_train, y_train, n_estimators=10, max_depth=3)
    assert model.n_estimators == 10
    assert model.max_depth == 3


# ------------------------------ suivi MLflow -----------------------------------
@pytest.fixture
def mlflow_local(tmp_path, monkeypatch):
    """Redirige MLflow vers une base SQLite temporaire : aucun serveur requis."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(model_pipeline, "TRACKING_URI", uri)


@pytest.fixture
def existing_run(mlflow_local, tmp_path):
    """Run vide, mémorisé dans last_run_id.txt comme après un entraînement."""
    model_pipeline._setup_mlflow()
    with mlflow.start_run() as run:
        pass
    (tmp_path / "last_run_id.txt").write_text(run.info.run_id)
    return run.info.run_id


def test_track_training_logs_params_tags_and_run_id(
    trained_model, prepared, mlflow_local, tmp_path
):
    params = {"n_estimators": 100, "max_depth": None}
    run_id = track_training(trained_model, prepared[0], params, run_name="test-run")
    run = mlflow.get_run(run_id)
    assert run.data.params["n_estimators"] == "100"
    assert run.data.params["n_train_rows"] == "48"
    assert run.data.tags["model_name"] == "RandomForestClassifier"
    assert (tmp_path / "last_run_id.txt").read_text() == run_id


def test_track_training_without_scaler_still_logs(
    trained_model, prepared, mlflow_local, tmp_path
):
    (tmp_path / "scaler.joblib").unlink()
    params = {"n_estimators": 100, "max_depth": None}
    run_id = track_training(trained_model, prepared[0], params)
    assert mlflow.get_run(run_id).info.status == "FINISHED"


def test_track_evaluation_logs_metrics_in_training_run(
    trained_model, prepared, existing_run
):
    _, x_test, _, y_test = prepared
    metrics = track_evaluation(trained_model, x_test, y_test)
    logged = mlflow.get_run(existing_run).data.metrics
    assert logged["accuracy"] == pytest.approx(metrics["accuracy"])
    assert {"precision", "recall", "f1"} <= set(logged)


def test_track_evaluation_without_previous_run_opens_new_run(
    trained_model, prepared, mlflow_local
):
    _, x_test, _, y_test = prepared
    track_evaluation(trained_model, x_test, y_test)
    runs = mlflow.search_runs(experiment_names=[model_pipeline.EXPERIMENT_NAME])
    assert len(runs) == 1


def test_track_evaluation_single_class_skips_roc_auc(
    trained_model, prepared, existing_run
):
    _, x_test, _, _ = prepared
    only_ones = np.ones(len(x_test), dtype=int)
    metrics = track_evaluation(trained_model, x_test, only_ones)
    assert "roc_auc" not in metrics


def test_track_training_logs_train_accuracy(trained_model, prepared, mlflow_local):
    x_train, _, y_train, _ = prepared
    run_id = track_training(trained_model, x_train, {}, y_train=y_train)
    expected = trained_model.score(x_train, y_train)
    logged = mlflow.get_run(run_id).data.metrics["train_accuracy"]
    assert logged == pytest.approx(expected)


# -------------------------- monitoring Elasticsearch ---------------------------
class FakeElasticsearch:
    """Remplace le client Elasticsearch : aucun serveur requis."""

    def __init__(self, index_exists=True):
        self.index_exists = index_exists
        self.indices = self
        self.documents = {}

    def exists(self, index):
        return self.index_exists

    def index(self, index, id, document):
        self.documents[id] = document


@pytest.fixture
def evaluated_run(trained_model, prepared, mlflow_local):
    """Run complet : entraîné puis évalué."""
    x_train, x_test, y_train, y_test = prepared
    params = {"n_estimators": 100, "max_depth": None}
    run_id = track_training(trained_model, x_train, params, "test-run", y_train)
    track_evaluation(trained_model, x_test, y_test, run_id)
    return run_id


def test_push_run_to_es_builds_expected_document(evaluated_run, monkeypatch):
    fake = FakeElasticsearch()
    monkeypatch.setattr(model_pipeline, "_es_client", lambda: fake)
    push_run_to_es(evaluated_run)
    document = fake.documents[evaluated_run]
    assert document["run_name"] == "test-run"
    assert document["experiment_name"] == model_pipeline.EXPERIMENT_NAME
    assert document["status"] == "FINISHED"
    assert document["duration_seconds"] > 0
    assert document["param_n_estimators"] == "100"
    assert document["metric_test_accuracy"] == document["metrics"]["accuracy"]
    assert isinstance(document["metric_train_accuracy"], float)


def test_push_run_to_es_twice_keeps_one_document(evaluated_run, monkeypatch):
    fake = FakeElasticsearch()
    monkeypatch.setattr(model_pipeline, "_es_client", lambda: fake)
    push_run_to_es(evaluated_run)
    push_run_to_es(evaluated_run)
    assert len(fake.documents) == 1


def test_push_run_to_es_missing_index_raises(evaluated_run, monkeypatch):
    fake = FakeElasticsearch(index_exists=False)
    monkeypatch.setattr(model_pipeline, "_es_client", lambda: fake)
    with pytest.raises(RuntimeError):
        push_run_to_es(evaluated_run)
