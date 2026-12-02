
import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    evaluate_model,
    load_model,
    load_scaler,
    predict,
    predict_observation,
    prepare_data,
    save_model,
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
