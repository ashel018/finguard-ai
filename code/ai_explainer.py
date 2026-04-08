"""
Logic-based AI explanation generator.
Produces human-readable insights for each flagged transaction — no external APIs.
"""
import pandas as pd


def _amount_explanation(row: pd.Series) -> str:
    amt = row["amount"]
    if amt >= 15000:
        return f"Extremely high transaction of ${amt:,.2f} — far exceeds normal spending patterns."
    elif amt >= 10000:
        return f"Very high transaction of ${amt:,.2f} — requires enhanced due diligence."
    elif amt >= 5000:
        return f"Elevated transaction amount of ${amt:,.2f} — above the monitoring threshold."
    return ""


def _time_explanation(row: pd.Series) -> str:
    h = int(row["time"])
    if 0 <= h <= 2:
        return f"Transaction occurred at {h}:00 AM — deep-night activity is rare and suspicious."
    elif 3 <= h <= 5:
        return f"Transaction at {h}:00 AM — early-morning transactions have higher fraud rates."
    return ""


def _location_explanation(row: pd.Series) -> str:
    loc = str(row["location"]).strip()
    from detector import FOREIGN_LOCATIONS
    if loc.lower() in FOREIGN_LOCATIONS:
        return f"Transaction from {loc} — a flagged high-risk jurisdiction."
    return ""


def _risk_summary(row: pd.Series) -> str:
    score = row.get("risk_score", 0)
    if score >= 0.75:
        return "⛔ CRITICAL RISK — Immediate review recommended."
    elif score >= 0.50:
        return "⚠️ HIGH RISK — Escalate to fraud team for investigation."
    elif score >= 0.30:
        return "🔶 MODERATE RISK — Monitor closely for follow-up activity."
    return "✅ LOW RISK — No immediate action required."


def generate_explanation(row: pd.Series) -> str:
    """Build a consolidated explanation string for a single transaction."""
    parts = [
        _amount_explanation(row),
        _time_explanation(row),
        _location_explanation(row),
    ]
    parts = [p for p in parts if p]
    summary = _risk_summary(row)

    if not parts:
        return summary

    explanation = " ".join(parts) + " " + summary
    return explanation


def explain_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add an 'ai_explanation' column to the dataframe."""
    df = df.copy()
    df["ai_explanation"] = df.apply(generate_explanation, axis=1)
    return df
