"""
Rule-based anomaly detection engine.
"""
import pandas as pd
import numpy as np

# Configurable thresholds
HIGH_AMOUNT_THRESHOLD = 5000.0
LATE_NIGHT_START = 0
LATE_NIGHT_END = 5
FOREIGN_LOCATIONS = {
    "lagos", "moscow", "beijing", "caracas", "tehran",
    "pyongyang", "havana", "minsk", "damascus",
}


def rule_based_score(row: pd.Series) -> dict:
    """
    Evaluate a single transaction against rule-based checks.
    Returns a dict with individual flags and a combined rule score (0-1).
    """
    flags = {}
    score = 0.0

    # --- High amount ---
    if row["amount"] >= HIGH_AMOUNT_THRESHOLD:
        ratio = min(row["amount"] / HIGH_AMOUNT_THRESHOLD, 3.0)  # cap at 3x
        flags["high_amount"] = True
        score += 0.35 * (ratio / 3.0)
    else:
        flags["high_amount"] = False

    # --- Late-night transaction ---
    hour = int(row["time"])
    if LATE_NIGHT_START <= hour <= LATE_NIGHT_END:
        flags["late_night"] = True
        score += 0.25
    else:
        flags["late_night"] = False

    # --- Foreign / suspicious location ---
    loc = str(row["location"]).strip().lower()
    if loc in FOREIGN_LOCATIONS:
        flags["foreign_location"] = True
        score += 0.30
    else:
        flags["foreign_location"] = False

    flags["rule_score"] = round(min(score, 1.0), 4)
    return flags


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Apply rule-based detection to the entire dataframe."""
    results = df.apply(rule_based_score, axis=1, result_type="expand")
    return pd.concat([df, results], axis=1)
