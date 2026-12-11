import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def train_models(df):
    encoders = {}
    cat_cols = ["Continent", "Region", "Country", "DestinationCity", "AttractionTypeName"]
    X = pd.DataFrame()

    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    X["VisitMonth"] = df["VisitMonth"].values
    X["UserAvgRating"] = df["UserAvgRating"].values
    X["ItemAvgRating"] = df["ItemAvgRating"].values

    y_reg = df["Rating"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_reg, test_size=0.2, random_state=42)

    reg_model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    reg_model.fit(X_tr, y_tr)
    reg_preds = reg_model.predict(X_te)

    reg_metrics = {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_te, reg_preds))), 3),
        "R2": round(float(r2_score(y_te, reg_preds)), 3),
    }

    le_mode = LabelEncoder()
    y_clf = le_mode.fit_transform(df["VisitModeLabel"].astype(str))
    encoders["VisitModeLabel"] = le_mode

    X_tc, X_ec, y_tc, y_ec = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
    clf_model = RandomForestClassifier(
        n_estimators=100, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf_model.fit(X_tc, y_tc)
    clf_preds = clf_model.predict(X_ec)

    clf_metrics = {
        "Accuracy": round(float(accuracy_score(y_ec, clf_preds) * 100), 1),
        "F1": round(float(f1_score(y_ec, clf_preds, average="macro")), 3),
    }

    return reg_model, clf_model, encoders, reg_metrics, clf_metrics
