import os
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("mlruns", exist_ok=True)

    with open(os.path.join("artifacts", "data_prep_artifacts.json"), "r") as f:
        manifest = json.load(f)

    train_df = pd.read_csv(manifest["artifacts"]["train_dataset"]["path"])
    test_df = pd.read_csv(manifest["artifacts"]["test_dataset"]["path"])

    X_train = train_df.drop(columns=["Engine_Condition"])
    y_train = train_df["Engine_Condition"]
    X_test = test_df.drop(columns=["Engine_Condition"])
    y_test = test_df["Engine_Condition"]

    db_path = os.path.abspath(os.path.join("mlruns", "mlflow.db"))
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("Predictive_Maintenance_Engine_Condition")

    model_configs = {
        "RandomForest": {
            "estimator": RandomForestClassifier(random_state=42, n_jobs=-1),
            "param_grid": {
                "n_estimators": (100, 150),
                "max_depth": (8, 12),
                "class_weight": (None, "balanced")
            }
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                random_state=42, eval_metric="logloss", tree_method="hist", n_jobs=-1
            ),
            "param_grid": {
                "n_estimators": (100, 150),
                "max_depth": (3, 6),
                "learning_rate": (0.05, 0.1)
            }
        }
    }

    results = []
    best_models = {}

    for name, cfg in model_configs.items():
        with mlflow.start_run(run_name=f"{name}_CI_Run") as run:
            grid = GridSearchCV(cfg["estimator"], cfg["param_grid"], cv=3, scoring="f1", n_jobs=-1)
            grid.fit(X_train, y_train)
            best_est = grid.best_estimator_
            best_models[name] = best_est

            preds = best_est.predict(X_test)
            probs = best_est.predict_proba(X_test)[:, 1]

            metrics = {
                "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "test_precision": round(float(precision_score(y_test, preds)), 4),
                "test_recall": round(float(recall_score(y_test, preds)), 4),
                "test_f1": round(float(f1_score(y_test, preds)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4)
            }
            mlflow.log_params(grid.best_params_)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(best_est, name=f"best_{name.lower()}", serialization_format="cloudpickle")

            results.append({"model_name": name, "run_id": run.info.run_id, "metrics": metrics})

    winner = max(results, key=lambda x: x["metrics"]["test_f1"])
    winner_name = winner["model_name"]
    joblib.dump(best_models[winner_name], os.path.join("models", "best_engine_model.pkl"))

    with open(os.path.join("models", "best_model_metadata.json"), "w") as f:
        json.dump({
            "selected_model": winner_name,
            "mlflow_run_id": winner["run_id"],
            "feature_columns": list(X_train.columns),
            "metrics": winner["metrics"]
        }, f, indent=4)

    print(f"Model Building COMPLETE: Best Model = {winner_name} (Test F1 = {winner['metrics']['test_f1']})")

if __name__ == "__main__":
    main()
