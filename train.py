from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from .preprocessing import make_preprocessor
from .models import build_model

def split_data(df, target_col, test_size=0.2, random_state=42):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
    y = pd.to_numeric(df[target_col], errors="coerce")
    if y.isna().any():
        raise ValueError("Target contains missing/non-numeric values.")
    y = y.astype(int)
    if y.nunique() != 2:
        raise ValueError("Target must contain exactly two classes (0 and 1).")
    X = df.drop(columns=[target_col]).copy()
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

def infer_feature_types(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical

def build_training_pipeline(X_train, model_name, balancing="Class Weight",
                            enable_outlier_capping=True):
    numeric, categorical = infer_feature_types(X_train)
    preprocessor = make_preprocessor(
        numeric, categorical, enable_outlier_capping=enable_outlier_capping
    )

    use_class_weight = balancing == "Class Weight"
    model = build_model(model_name, use_class_weight=use_class_weight)

    if balancing == "SMOTE":
        return ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", model),
        ])
    return ImbPipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

def train_model(df, target_col, model_name, balancing="Class Weight",
                test_size=0.2, random_state=42, enable_outlier_capping=True):
    X_train, X_test, y_train, y_test = split_data(
        df, target_col, test_size=test_size, random_state=random_state
    )
    pipeline = build_training_pipeline(
        X_train, model_name, balancing, enable_outlier_capping
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    return {
        "pipeline": pipeline,
        "X_test": X_test,
        "y_test": y_test,
        "probabilities": probabilities,
        "model_name": model_name,
        "balancing": balancing,
        "target_col": target_col,
        "test_size": test_size,
        "random_state": random_state,
        "feature_columns": X_train.columns.tolist(),
    }

def save_bundle(bundle, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)

def load_bundle(path):
    return joblib.load(path)
