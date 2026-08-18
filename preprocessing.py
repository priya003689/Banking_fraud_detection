from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .outlier import IQRCapper

def make_preprocessor(numeric_features, categorical_features, enable_outlier_capping=True):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if enable_outlier_capping:
        num_steps.append(("iqr_capper", IQRCapper(factor=1.5)))
    num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(num_steps)

    transformers = [
        ("num", numeric_pipeline, numeric_features),
    ]
    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")
