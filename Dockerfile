FROM python:3.12-slim

LABEL maintainer="Imen Hafiane - 4DAS12"
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que la liste ne change pas
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Le code de l'API, puis le modèle champion et son scaler (dans /app)
COPY app.py model_pipeline.py ./
COPY model/ ./

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
