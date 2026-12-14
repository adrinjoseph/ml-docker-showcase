from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_service.config import Settings

N_FEATURES = 4


def build_pipeline(s: Settings) -> Pipeline:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    pre = ColumnTransformer([("num", num, list(range(N_FEATURES)))])
    clf = HistGradientBoostingClassifier(
        max_iter=s.max_iter, learning_rate=s.learning_rate, random_state=s.seed
    )
    return Pipeline([("pre", pre), ("clf", clf)])
