import pandas as pd
import joblib
import logging
import yaml
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, roc_auc_score
from xgboost import XGBClassifier

from src.preprocess import StudentDataPreprocessor
from src.balance import apply_smote

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_model_grid(config):
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, class_weight=None),
            config["models"]["logistic_regression"]
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42),
            config["models"]["random_forest"]
        ),
        "xgboost": (
            XGBClassifier(eval_metric="logloss", random_state=42),
            config["models"]["xgboost"]
        )
    }

def train_and_compare(config_path="config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    df = pd.read_csv(config["data"]["path"])
    pre = StudentDataPreprocessor(config_path)
    X, y = pre.fit_transform(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y
    )

    X_train_bal, y_train_bal = apply_smote(
        X_train, y_train,
        sampling_strategy=config["smote"]["sampling_strategy"],
        k_neighbors=config["smote"]["k_neighbors"]
    )

    results = {}
    best_overall = {"name": None, "f1": 0, "model": None}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, (model, param_grid) in get_model_grid(config).items():
        logger.info(f"Training {name}...")
        grid = GridSearchCV(model, param_grid, cv=cv, scoring="f1", n_jobs=-1)
        grid.fit(X_train_bal, y_train_bal)

        best_model = grid.best_estimator_
        preds = best_model.predict(X_test)
        probs = best_model.predict_proba(X_test)[:, 1]

        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        results[name] = {
            "f1_score": f1,
            "auc": auc,
            "best_params": grid.best_params_,
            "report": classification_report(y_test, preds, output_dict=True)
        }

        logger.info(f"{name} — F1: {f1:.4f}, AUC: {auc:.4f}")

        if f1 > best_overall["f1"]:
            best_overall = {"name": name, "f1": f1, "model": best_model}

    logger.info(f"Best model: {best_overall['name']} (F1: {best_overall['f1']:.4f})")

    joblib.dump(best_overall["model"], "models/best_model.pkl")
    pre.save("models/preprocessor.pkl")
    joblib.dump(results, "models/training_results.pkl")

    return results, best_overall

if __name__ == "__main__":
    train_and_compare()
