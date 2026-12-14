from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ML_")

    model_path: Path = Path("artifacts/model.joblib")
    metrics_path: Path = Path("artifacts/metrics.json")
    cv_folds: int = 5
    max_iter: int = 100
    learning_rate: float = 0.1
    seed: int = 42
