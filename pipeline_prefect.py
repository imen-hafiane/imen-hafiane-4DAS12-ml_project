import argparse
import inspect
import subprocess
import sys
import time
import os
import shutil
from pathlib import Path
import requests
from prefect import flow, get_run_logger, task

PYTHON = sys.executable
SOURCE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
TEST_FILE = "test_model_pipeline.py"
REPO_URL = os.environ.get(
    "REPO_URL", "https://github.com/imen-hafiane/imen-hafiane-4DAS12-ml_project"
)


def _run(cmd):
    """Exécute une commande et lève une erreur si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec (code {result.returncode}) : {' '.join(cmd)}")


# ---------------------------- TASKS : environnement -----------------------------
@task(name="install-dependencies")
def install_dependencies():
    _run(
        [
            PYTHON,
            "-m",
            "pip",
            "install",
            "--default-timeout=100",
            "--retries",
            "10",
            "-r",
            "requirements.txt",
        ]
    )


@task(name="fetch-project")
def fetch_project():
    """Met à jour le dépôt s'il existe, sinon le clone."""
    if Path(".git").exists():
        _run(["git", "pull", "--ff-only"])
    else:
        _run(["git", "clone", REPO_URL, "."])


@task(name="clean-artifacts")
def clean_artifacts():
    """Supprime les fichiers générés (modèle, scaler, caches)."""
    for name in ["model.joblib", "scaler.joblib"]:
        Path(name).unlink(missing_ok=True)
    for folder in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(folder, ignore_errors=True)


# ---------------------------- TASKS : suivi du code -----------------------------
@task(name="format-code")
def format_code():
    _run([PYTHON, "-m", "black", *SOURCE_FILES])


@task(name="check-quality")
def check_quality():
    _run([PYTHON, "-m", "flake8", "--max-line-length=88", *SOURCE_FILES])


@task(name="check-security")
def check_security():
    _run([PYTHON, "-m", "bandit", "-q", "-ll", *SOURCE_FILES])


@task(name="run-unit-tests")
def run_unit_tests():
    _run([PYTHON, "-m", "pytest", "-q", TEST_FILE])


# ---------------------------- TASKS : data / modèle -----------------------------
@task(name="prepare-data")
def prepare_data():
    _run([PYTHON, "main.py", "--prepare"])


def training_args(n_estimators, max_depth, run_name=None):
    """Options de main.py pour l'entraînement (hyperparamètres, nom du run)."""
    args = ["--n-estimators", str(n_estimators)]
    if max_depth is not None:
        args += ["--max-depth", str(max_depth)]
    if run_name:
        args += ["--run-name", run_name]
    return args


@task(name="train-model")
def train_model(n_estimators=100, max_depth=None, run_name=None):
    options = training_args(n_estimators, max_depth, run_name)
    _run([PYTHON, "main.py", "--train", *options])
    # main.py tourne dans un autre processus : il transmet le run_id par ce fichier.
    return Path("last_run_id.txt").read_text().strip()


@task(name="save-model")
def save_model(n_estimators=100, max_depth=None):
    options = training_args(n_estimators, max_depth)
    _run([PYTHON, "main.py", "--save", *options])


@task(name="load-model")
def load_model():
    _run([PYTHON, "main.py", "--load"])


@task(name="evaluate-model")
def evaluate_model():
    _run([PYTHON, "main.py", "--evaluate"])


@task(name="predict")
def predict():
    _run([PYTHON, "main.py", "--predict"])


# ------------------------- TASKS : monitoring (Elasticsearch) --------------------
ES_URL = os.environ.get("ES_URL", "http://localhost:9200")


@task(name="verifier-es")
def verifier_es():
    """Arrête le flow dès le début si Elasticsearch ne répond pas."""
    try:
        requests.get(ES_URL, timeout=5).raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"Elasticsearch ne répond pas sur {ES_URL} : docker compose up -d"
        ) from error


@task(name="envoyer_monitoring", retries=2, retry_delay_seconds=10)
def envoyer_monitoring(run_id):
    """Envoie le run MLflow (paramètres et métriques) dans Elasticsearch."""
    from model_pipeline import push_run_to_es

    document = push_run_to_es(run_id)
    get_run_logger().info("Run envoyé dans Elasticsearch : %s", document)


def envoyer_sans_bloquer(run_id):
    """Un échec de l'envoi est signalé, mais ne fait pas échouer le flow."""
    state = envoyer_monitoring(run_id, return_state=True)
    if state.is_failed():
        get_run_logger().warning(
            "Run %s non envoyé à Elasticsearch (il reste dans MLflow).", run_id
        )


# --------------------------------- FLOWS ---------------------------------------
@flow(name="clean", log_prints=True)
def flow_clean():
    clean_artifacts()


@flow(name="install", log_prints=True)
def flow_install():
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train", log_prints=True)
def flow_train(n_estimators=100, max_depth=None, run_name=None):
    verifier_es()
    start_mlflow()
    prepare_data()
    run_id = train_model(n_estimators, max_depth, run_name)
    evaluate_model()
    envoyer_sans_bloquer(run_id)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    start_mlflow()
    load_model()
    evaluate_model()


@flow(name="predict", log_prints=True)
def flow_predict():
    predict()


# 0.0.0.0 : l'API doit être joignable depuis Windows (WSL) ; usage local uniquement.
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8001"


@task(name="start-api")
def start_api():
    """Lance le serveur Uvicorn (reste actif jusqu'à Ctrl+C)."""
    logger = get_run_logger()
    logger.info("Documentation : http://127.0.0.1:%s/docs", API_PORT)
    command = [
        PYTHON,
        "-m",
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        API_HOST,
        "--port",
        API_PORT,
    ]
    try:
        subprocess.run(command, check=True)
    except KeyboardInterrupt:
        logger.info("API arrêtée par l'utilisateur.")


@flow(name="api", log_prints=True)
def flow_api():
    start_api()


MLFLOW_PORT = "5000"
MLFLOW_URL = f"http://127.0.0.1:{MLFLOW_PORT}"
# 0.0.0.0 : interface joignable depuis Windows (WSL) ; usage local uniquement.
MLFLOW_HOST = "0.0.0.0"  # nosec B104


def mlflow_is_up():
    """Indique si le serveur MLflow répond sur /health."""
    try:
        return requests.get(f"{MLFLOW_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


@task(name="start-mlflow")
def start_mlflow(wait_seconds=60):
    """Démarre le serveur MLflow en arrière-plan s'il n'est pas déjà lancé."""
    logger = get_run_logger()
    if mlflow_is_up():
        logger.info("MLflow déjà démarré : %s", MLFLOW_URL)
        return
    command = [
        PYTHON,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        "sqlite:///mlflow.db",
        "--host",
        MLFLOW_HOST,
        "--port",
        MLFLOW_PORT,
    ]
    with open("mlflow.log", "ab") as log_file:
        # start_new_session : le serveur survit à la fin du flow.
        subprocess.Popen(
            command, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
        )
    for _ in range(wait_seconds):
        if mlflow_is_up():
            logger.info("MLflow démarré : %s", MLFLOW_URL)
            return
        time.sleep(1)
    raise RuntimeError("MLflow n'a pas démarré : voir mlflow.log")


@task(name="stop-mlflow")
def stop_mlflow():
    """Arrête le serveur MLflow ([m] : pkill ne doit pas se détecter lui-même)."""
    logger = get_run_logger()
    subprocess.run(["pkill", "-f", "[m]lflow.server"], check=False)
    time.sleep(2)
    if mlflow_is_up():
        raise RuntimeError("MLflow répond encore après l'arrêt.")
    logger.info("MLflow arrêté.")


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    start_mlflow()


@flow(name="mlflow-stop", log_prints=True)
def flow_mlflow_stop():
    stop_mlflow()


@flow(name="all", log_prints=True)
def flow_all(n_estimators=100, max_depth=None, run_name=None):
    fetch_project()
    start_mlflow()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()
    prepare_data()
    run_id = train_model(n_estimators, max_depth, run_name)
    save_model(n_estimators, max_depth)
    evaluate_model()
    envoyer_sans_bloquer(run_id)


# --------------------------------- Docker (CD) -----------------------------------
DOCKER_ID = os.environ.get("DOCKER_ID", "imenhafiane")
IMAGE_NAME = "imen_hafiane_4das12_mlops"
IMAGE_TAG = os.environ.get("IMAGE_TAG", "1.0")
CONTAINER_NAME = "api_mlops"
HOST_PORT = "8001"  # le port 8000 est pris par le relais webhook
LOCAL_IMAGE = f"{IMAGE_NAME}:{IMAGE_TAG}"
HUB_IMAGE = f"{DOCKER_ID}/{IMAGE_NAME}:{IMAGE_TAG}"


def api_container_ready():
    """Indique si l'API du conteneur répond et si son modèle est chargé."""
    try:
        response = requests.get(f"http://127.0.0.1:{HOST_PORT}/health", timeout=2)
        return response.status_code == 200 and response.json()["model_loaded"]
    except (requests.RequestException, ValueError, KeyError):
        return False


@task(name="exporter-modele")
def exporter_modele():
    """Exporte le modèle champion du Registry MLflow dans model/."""
    _run([PYTHON, "export_model.py"])


@task(name="construire-image")
def construire_image():
    """Construit l'image avec le nom imposé et un tag de version."""
    _run(["docker", "build", "-t", LOCAL_IMAGE, "."])


@task(name="pousser-image")
def pousser_image():
    """Tague l'image avec l'identifiant Docker Hub, puis la publie."""
    _run(["docker", "tag", LOCAL_IMAGE, HUB_IMAGE])
    _run(["docker", "push", HUB_IMAGE])


@task(name="lancer-conteneur")
def lancer_conteneur():
    """Supprime l'ancien conteneur s'il existe, puis lance le nouveau."""
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True)
    _run(
        [
            "docker",
            "run",
            "-d",
            "-p",
            f"{HOST_PORT}:8000",
            "--name",
            CONTAINER_NAME,
            HUB_IMAGE,
        ]
    )


@task(name="verifier-api")
def verifier_api(wait_seconds=60):
    """Attend que l'API du conteneur réponde (route /health)."""
    logger = get_run_logger()
    for _ in range(wait_seconds):
        if api_container_ready():
            logger.info("API du conteneur prête : http://127.0.0.1:%s/docs", HOST_PORT)
            return
        time.sleep(1)
    raise RuntimeError(f"L'API ne répond pas : docker logs {CONTAINER_NAME}")


@flow(name="cd", log_prints=True)
def flow_cd():
    start_mlflow()
    exporter_modele()
    construire_image()
    pousser_image()
    lancer_conteneur()
    verifier_api()


FLOWS = {
    "clean": flow_clean,
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "api": flow_api,
    "cd": flow_cd,
    "mlflow": flow_mlflow,
    "mlflow-stop": flow_mlflow_stop,
    "all": flow_all,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML orchestré par Prefect")
    parser.add_argument("--flow", choices=sorted(FLOWS), default="all")
    parser.add_argument("--n-estimators", type=int, default=100, help="Nombre d'arbres")
    parser.add_argument("--max-depth", type=int, default=None, help="Profondeur max")
    parser.add_argument("--run-name", default=None, help="Nom du run MLflow")
    args = parser.parse_args()
    options = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "run_name": args.run_name,
    }
    flow = FLOWS[args.flow]
    accepted = inspect.signature(flow.fn).parameters
    flow(**{name: value for name, value in options.items() if name in accepted})


if __name__ == "__main__":
    main()
