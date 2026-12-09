import argparse
import inspect
import subprocess
import sys
import os
import shutil
from pathlib import Path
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
    prepare_data()
    train_model(n_estimators, max_depth, run_name)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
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


@flow(name="all", log_prints=True)
def flow_all(n_estimators=100, max_depth=None, run_name=None):
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()
    prepare_data()
    train_model(n_estimators, max_depth, run_name)
    save_model(n_estimators, max_depth)
    evaluate_model()


FLOWS = {
    "clean": flow_clean,
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "api": flow_api,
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
