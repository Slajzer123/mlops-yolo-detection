"""ЛР4: реєстрація найкращої моделі в MLflow Model Registry.

Знаходить run з найбільшим best_mAP50_95 в експерименті, реєструє його модель
(артефакт model/best.pt) як нову версію та призначає alias і тег стадії.

    export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
    python scripts/register_best_model.py --stage Production
"""
from argparse import ArgumentParser
import os

import mlflow
from mlflow import MlflowClient


def parse_args():
    p = ArgumentParser(description="Register best YOLO run in MLflow Model Registry")
    p.add_argument("--experiment", default="Construction-PPE-YOLO-Automated")
    p.add_argument("--model-name", default="construction-ppe-yolo11n")
    p.add_argument("--metric", default="best_mAP50_95")
    p.add_argument("--stage", default="Staging", choices=["Staging", "Production"])
    return p.parse_args()


def main():
    args = parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    runs = mlflow.search_runs(experiment_names=[args.experiment],
                              filter_string="attributes.status = 'FINISHED'",
                              order_by=[f"metrics.{args.metric} DESC"], max_results=1, output_format="list")
    if not runs:
        raise SystemExit(f"Не знайдено завершених run в експерименті {args.experiment}")
    best = runs[0]
    print(f"Best run: {best.info.run_name} ({best.info.run_id}) {args.metric}={best.data.metrics[args.metric]:.4f}")

    # best.pt логується як звичайний артефакт (не MLflow flavor), тому версію створюємо
    # напряму з каталогу артефактів run: source = <artifact_uri>/model
    try:
        client.create_registered_model(
            args.model_name,
            description="YOLO11n, Construction-PPE-small, detection of PPE on construction sites")
    except mlflow.exceptions.MlflowException:
        pass  # модель уже зареєстрована: додаємо нову версію
    version = client.create_model_version(
        name=args.model_name,
        source=f"{best.info.artifact_uri}/model",
        run_id=best.info.run_id,
        tags={"run_name": best.info.run_name},
    )
    client.update_model_version(args.model_name, version.version,
                                description=f"{args.metric}={best.data.metrics[args.metric]:.4f}, run={best.info.run_name}")
    # Стадії (Staging/Production) у MLflow 3 реалізуються через aliases + теги
    client.set_registered_model_alias(args.model_name, args.stage.lower(), version.version)
    client.set_model_version_tag(args.model_name, version.version, "stage", args.stage)
    client.set_model_version_tag(args.model_name, version.version, args.metric,
                                 f"{best.data.metrics[args.metric]:.4f}")
    print(f"Registered {args.model_name} v{version.version} with alias '@{args.stage.lower()}'")
    print(f"Download: mlflow.artifacts.download_artifacts('models:/{args.model_name}@{args.stage.lower()}')")


if __name__ == "__main__":
    main()
