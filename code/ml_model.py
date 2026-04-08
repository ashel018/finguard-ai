"""
Machine-learning anomaly detection using Isolation Forest.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler


def ml_anomaly_detection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run Isolation Forest on the transaction data.
    Adds 'ml_anomaly' (0/1) and 'ml_score' (0-1) columns.
    """
    df = df.copy()

    # Encode location
    le = LabelEncoder()
    df["location_encoded"] = le.fit_transform(df["location"].astype(str))

    features = df[["amount", "time", "location_encoded"]].values

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    contamination = min(0.15, max(0.02, 5 / len(df))) if len(df) > 10 else 0.1

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )
    iso.fit(features_scaled)

    predictions = iso.predict(features_scaled)          # 1 = normal, -1 = anomaly
    raw_scores = iso.decision_function(features_scaled) # lower = more anomalous

    # Convert to 0-1 scale (1 = most anomalous)
    min_s, max_s = raw_scores.min(), raw_scores.max()
    if max_s - min_s > 0:
        ml_score = 1 - (raw_scores - min_s) / (max_s - min_s)
    else:
        ml_score = np.zeros(len(raw_scores))

    df["ml_anomaly"] = (predictions == -1).astype(int)
    df["ml_score"] = np.round(ml_score, 4)

    df.drop(columns=["location_encoded"], inplace=True)
    return df
