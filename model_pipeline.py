import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

GENDER_CODES = {"Female": 0, "Male": 1}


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
        X, y, test_size=0.2, random_state=1
    )

    # Normalisation (fit sur le train uniquement)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler pour une utilisation ultérieure
    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un RandomForest (100 arbres) et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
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
    """Prédit la sortie pour une observation donnée."""
    columns = list(scaler.feature_names_in_)
    missing = [name for name in columns if name not in features]
    if missing:
        raise ValueError(f"Features manquantes : {missing}")
    row = dict(features)
    if row.get("Gender") in GENDER_CODES:
        row["Gender"] = GENDER_CODES[row["Gender"]]
    x_new = scaler.transform(pd.DataFrame([row], columns=columns))
    return int(model.predict(x_new)[0])
