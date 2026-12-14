import json

import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score

from ml_service.config import Settings
from ml_service.pipeline import build_pipeline


def main() -> None:
    s = Settings()
    d = load_iris()
    pipe = build_pipeline(s)
    cv = cross_val_score(pipe, d.data, d.target, cv=s.cv_folds)
    pipe.fit(d.data, d.target)
    classes: list[str] = d.target_names.tolist()
    s.model_path.parent.mkdir(parents=True, exist_ok=True)
    s.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipe": pipe, "classes": classes}, s.model_path)
    metrics = {
        "cv_folds": s.cv_folds,
        "cv_accuracy_mean": float(cv.mean()),
        "cv_accuracy_std": float(cv.std()),
        "cv_scores": cv.tolist(),
        "n_samples": int(d.data.shape[0]),
        "classes": classes,
        "params": {"max_iter": s.max_iter, "learning_rate": s.learning_rate, "seed": s.seed},
    }
    s.metrics_path.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
