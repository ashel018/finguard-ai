"""
Utility functions for data cleaning and sample data generation.
"""
import pandas as pd
import numpy as np


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase with underscores."""
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


REQUIRED_COLUMNS = ["transaction_id", "amount", "time", "location"]


def validate_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Validate and coerce the dataframe to the expected schema.
    Returns (cleaned_df, list_of_warnings).
    """
    warnings = []
    df = clean_column_names(df)

    # Map common alternative names
    aliases = {
        "id": "transaction_id", "trans_id": "transaction_id", "txn_id": "transaction_id",
        "amt": "amount", "value": "amount",
        "timestamp": "time", "hour": "time", "datetime": "time",
        "loc": "location", "city": "location", "country": "location",
    }
    df.rename(columns={k: v for k, v in aliases.items() if k in df.columns and v not in df.columns}, inplace=True)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        for col in missing:
            if col == "transaction_id":
                df[col] = range(1, len(df) + 1)
                warnings.append(f"Generated '{col}' column automatically.")
            elif col == "amount":
                df[col] = np.random.uniform(10, 5000, len(df))
                warnings.append(f"Generated random '{col}' column.")
            elif col == "time":
                df[col] = np.random.randint(0, 24, len(df))
                warnings.append(f"Generated random '{col}' (hour) column.")
            elif col == "location":
                df[col] = np.random.choice(["New York", "London", "Tokyo", "Lagos"], len(df))
                warnings.append(f"Generated random '{col}' column.")

    # Coerce amount to numeric
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)

    # Coerce time to numeric hour 0-23
    if df["time"].dtype == object:
        try:
            df["time"] = pd.to_datetime(df["time"], errors="coerce").dt.hour.fillna(12).astype(int)
        except Exception:
            df["time"] = 12
            warnings.append("Could not parse time column; defaulting to 12.")
    df["time"] = df["time"].astype(float).clip(0, 23).astype(int)

    df["location"] = df["location"].astype(str).fillna("Unknown")
    df["transaction_id"] = df["transaction_id"].astype(str)

    return df[REQUIRED_COLUMNS], warnings


def generate_sample_data(n: int = 200) -> pd.DataFrame:
    """Generate a realistic sample transaction dataset."""
    rng = np.random.default_rng(42)
    domestic = ["New York", "Chicago", "Los Angeles", "Houston", "Miami"]
    foreign = ["Lagos", "Moscow", "Beijing", "Caracas"]

    ids = [f"TXN-{i:05d}" for i in range(1, n + 1)]
    amounts = np.round(rng.exponential(500, n), 2)
    # Inject some high-value outliers
    outlier_idx = rng.choice(n, size=int(n * 0.08), replace=False)
    amounts[outlier_idx] = rng.uniform(8000, 25000, len(outlier_idx))

    hours = rng.choice(24, n, p=_hour_distribution())
    locations = [
        rng.choice(foreign) if rng.random() < 0.12 else rng.choice(domestic)
        for _ in range(n)
    ]

    return pd.DataFrame({
        "transaction_id": ids,
        "amount": amounts,
        "time": hours,
        "location": locations,
    })


def _hour_distribution():
    """Weighted hour distribution – most transactions during business hours."""
    weights = np.array([
        1, 1, 0.5, 0.5, 0.5, 1,      # 0-5
        3, 5, 7, 8, 9, 9,             # 6-11
        8, 8, 9, 9, 8, 7,             # 12-17
        5, 4, 3, 2, 2, 1,             # 18-23
    ], dtype=float)
    return weights / weights.sum()
