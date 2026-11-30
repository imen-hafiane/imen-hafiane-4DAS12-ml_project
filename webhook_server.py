"""Récepteur GitHub -> Prefect : lance un déploiement à chaque push sur main."""

import hashlib
import hmac
import json
import os

from fastapi import FastAPI, HTTPException, Request
from prefect.deployments import run_deployment

DEPLOYMENT = "all/ml-pipeline-all"
BRANCH = "refs/heads/main"
SECRET = os.environ.get("WEBHOOK_SECRET", "")

app = FastAPI()


def signature_valide(body: bytes, header: str) -> bool:
    attendu = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(attendu, header or "")


@app.post("/webhook")
async def webhook(request: Request):
    body = await request.body()
    if not SECRET or not signature_valide(
        body, request.headers.get("X-Hub-Signature-256")
    ):
        raise HTTPException(status_code=401, detail="Signature invalide")
    if request.headers.get("X-GitHub-Event") != "push":
        return {"status": "événement ignoré"}
    if json.loads(body).get("ref") != BRANCH:
        return {"status": "branche ignorée"}
    await run_deployment(name=DEPLOYMENT, timeout=0)
    return {"status": "pipeline lancé"}
