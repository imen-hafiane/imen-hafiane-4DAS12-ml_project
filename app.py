from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, load_scaler, predict_observation

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle et le scaler une seule fois, au démarrage."""
    ml["model"] = load_model(MODEL_PATH)
    ml["scaler"] = load_scaler(SCALER_PATH)
    yield
    ml.clear()


app = FastAPI(title="API de prédiction du churn", lifespan=lifespan)


class CustomerFeatures(BaseModel):
    """Caractéristiques d'un client (mêmes noms que dans Churn_Modelling.csv)."""

    CreditScore: int = Field(ge=300, le=900, description="Score de crédit")
    Gender: Literal["Female", "Male"] = Field(description="Genre du client")
    Age: int = Field(ge=18, le=100, description="Âge en années")
    Tenure: int = Field(ge=0, le=50, description="Ancienneté en années")
    Balance: float = Field(ge=0, description="Solde du compte")
    NumOfProducts: int = Field(ge=1, le=10, description="Nombre de produits")
    HasCrCard: int = Field(ge=0, le=1, description="1 = a une carte de crédit")
    IsActiveMember: int = Field(ge=0, le=1, description="1 = membre actif")
    EstimatedSalary: float = Field(ge=0, description="Salaire estimé")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in ml}


@app.post("/predict")
def predict_churn(features: CustomerFeatures):
    """Prédit si le client va quitter la banque (1) ou rester (0).
    Args: features: les caractéristiques du client (validées par Pydantic).
    Returns: Un dictionnaire {"prediction": 0 ou 1}."""

    try:
        prediction = predict_observation(
            ml["model"], ml["scaler"], features.model_dump()
        )
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Erreur de prédiction : {error}"
        ) from error
    return {"prediction": prediction}
