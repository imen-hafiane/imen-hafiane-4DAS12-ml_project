from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    flow_clean,
    flow_install,
    flow_mlflow,
    flow_all,
    flow_code,
    flow_evaluate,
    flow_predict,
    flow_train,
)

TZ = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        # Planifiés
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedules=[CronSchedule(cron="0 2 * * *", timezone=TZ)],
            tags=["mlops", "full-pipeline"],
        ),
        flow_train.to_deployment(
            name="ml-pipeline-train",
            schedules=[CronSchedule(cron="0 3 * * 1", timezone=TZ)],
            tags=["mlops", "training"],
        ),
        flow_predict.to_deployment(
            name="ml-pipeline-predict",
            schedules=[CronSchedule(cron="0 * * * *", timezone=TZ)],
            tags=["mlops", "prediction"],
        ),
        # Manuels uniquement (aucune planification)
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]
        ),
        flow_install.to_deployment(name="ml-pipeline-install", tags=["mlops", "setup"]),
        flow_clean.to_deployment(
            name="ml-pipeline-clean", tags=["mlops", "maintenance"]
        ),
        flow_mlflow.to_deployment(
            name="ml-pipeline-mlflow", tags=["mlops", "tracking"]
        ),
        flow_code.to_deployment(
            name="ml-pipeline-code", tags=["mlops", "code-quality"]
        ),
    )
