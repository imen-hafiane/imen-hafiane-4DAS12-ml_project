"""Interface web Streamlit pour l'API FastAPI de prédiction du churn."""

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8001")
TIMEOUT = 5  # secondes

st.set_page_config(page_title="Prédiction du churn", layout="centered")

YES_NO = {1: "Oui", 0: "Non"}
GENDERS = {"Female": "Femme", "Male": "Homme"}


def api_is_up():
    """Vérifie que l'API répond et que son modèle est chargé."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.status_code == 200 and response.json()["model_loaded"]
    except (requests.RequestException, ValueError, KeyError):
        return False


def validation_message(response):
    """Résume les erreurs 422 renvoyées par la validation Pydantic."""
    try:
        errors = response.json()["detail"]
        return " ; ".join(
            f"{'.'.join(str(p) for p in e['loc'][1:])} : {e['msg']}" for e in errors
        )
    except (ValueError, KeyError, TypeError):
        return "réponse illisible"


def request_prediction(payload):
    """Appelle POST /predict et retourne (prédiction, message d'erreur)."""
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=TIMEOUT)
    except requests.Timeout:
        return None, "L'API met trop de temps à répondre."
    except requests.ConnectionError:
        return None, f"Impossible de joindre l'API ({API_URL}). Est-elle démarrée ?"
    if response.status_code == 200:
        return response.json()["prediction"], None
    if response.status_code == 422:
        return None, f"Données refusées par l'API : {validation_message(response)}"
    if response.status_code == 500:
        return None, "Erreur interne de l'API : consultez uvicorn.log."
    return None, f"Réponse inattendue de l'API (code {response.status_code})."


# --------------------------- Barre latérale : état de l'API ----------------------
with st.sidebar:
    st.header("État de l'API")
    if api_is_up():
        st.success("API joignable, modèle chargé")
    else:
        st.error("API injoignable ou modèle non chargé")
    st.caption(f"Adresse : {API_URL}")

# ------------------------------------ Page --------------------------------------
st.title("Prédiction de départ d'un client")
st.write(
    "Renseignez les caractéristiques du client : le modèle estime s'il va "
    "quitter la banque. Le calcul est fait par l'API FastAPI."
)

with st.form("customer_form"):
    left, right = st.columns(2)
    credit_score = left.number_input(
        "Score de crédit", min_value=300, max_value=900, value=619, step=1
    )
    gender = left.selectbox("Genre", list(GENDERS), format_func=GENDERS.get)
    age = left.number_input("Âge", min_value=18, max_value=100, value=42, step=1)
    tenure = left.number_input(
        "Ancienneté (années)", min_value=0, max_value=10, value=2, step=1
    )
    balance = left.number_input(
        "Solde du compte", min_value=0.0, max_value=300000.0, value=0.0, step=1000.0
    )
    num_products = right.number_input(
        "Nombre de produits", min_value=1, max_value=4, value=1, step=1
    )
    has_card = right.selectbox("Carte de crédit", list(YES_NO), format_func=YES_NO.get)
    is_active = right.selectbox("Membre actif", list(YES_NO), format_func=YES_NO.get)
    salary = right.number_input(
        "Salaire estimé",
        min_value=0.0,
        max_value=300000.0,
        value=101348.88,
        step=1000.0,
    )
    submitted = st.form_submit_button("Prédire")

if submitted:
    payload = {
        "CreditScore": credit_score,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": salary,
    }
    with st.spinner("Prédiction en cours..."):
        prediction, error = request_prediction(payload)
    if error:
        st.error(error)
    elif prediction == 1:
        st.warning("Le client va probablement quitter la banque.")
        st.metric("Prédiction du modèle", "Départ probable")
    else:
        st.success("Le client va probablement rester.")
        st.metric("Prédiction du modèle", "Client fidèle")
