# Commandes du projet. Les lignes de commande commencent par ">" au lieu d'une
# tabulation, pour éviter les problèmes de copier-coller.
.RECIPEPREFIX = >
MLFLOW_PORT ?= 5000
MLFLOW_URL = http://127.0.0.1:$(MLFLOW_PORT)

.PHONY: mlflow mlflow-stop mlflow-status

# Démarre le serveur MLflow en arrière-plan (sans rien faire s'il tourne déjà).
mlflow:
> @if curl -sf $(MLFLOW_URL)/health > /dev/null; then \
>   echo "MLflow est déjà démarré : $(MLFLOW_URL)"; \
> else \
>   nohup mlflow server --backend-store-uri sqlite:///mlflow.db \
>     --host 0.0.0.0 --port $(MLFLOW_PORT) > mlflow.log 2>&1 & \
>   for i in $$(seq 1 30); do \
>     curl -sf $(MLFLOW_URL)/health > /dev/null && break; \
>     sleep 1; \
>   done; \
>   if curl -sf $(MLFLOW_URL)/health > /dev/null; then \
>     echo "MLflow démarré : $(MLFLOW_URL)"; \
>   else \
>     echo "Échec du démarrage : voir mlflow.log"; exit 1; \
>   fi; \
> fi

# Arrête le serveur MLflow. Les crochets de [m]lflow évitent que pkill ne
# détecte (et ne tue) sa propre ligne de commande.
mlflow-stop:
> @if pkill -f "[m]lflow.server"; then \
>   sleep 2; echo "MLflow arrêté"; \
> else \
>   echo "MLflow n'était pas démarré"; \
> fi

mlflow-status:
> @curl -sf $(MLFLOW_URL)/health > /dev/null \
>   && echo "MLflow est démarré : $(MLFLOW_URL)" \
>   || echo "MLflow est arrêté"
