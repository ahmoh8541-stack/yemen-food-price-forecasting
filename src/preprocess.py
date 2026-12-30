from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "YEM_RTFP_mkt_2009_2026-12-14.csv"
OUT_PATH = BASE_DIR / "data" / "processed" / "yemen_prices_clean.csv"

COMMODITIES = ["wheat", "wheat_flour", "rice", "sugar", "oil", "food_price_index"]


def preprocess():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at: {RAW_PATH}\n"
            "Please place YEM_RTFP_mkt_2009_2026-12-14.csv inside data/raw/."
        )

    df = pd.read_csv(RAW_PATH)
    df["price_date"] = pd.to_datetime(df["price_date"])
    df = df.sort_values(["adm2_name", "price_date"]).reset_index(drop=True)

    base_cols = [
        "adm1_name",
        "adm2_name",
        "mkt_name",
        "geo_id",
        "price_date",
        "year",
        "month",
        "currency",
        "spatially_interpolated",
    ]
    base_cols = [col for col in base_cols if col in df.columns]

    target_cols = []
    for c in COMMODITIES:
        for prefix in ["c_", "inflation_", "trust_"]:
            col = f"{prefix}{c}"
            if col in df.columns:
                target_cols.append(col)

    clean = df[base_cols + target_cols].copy()

    # Anomaly detection using Rolling Z-Score (6-month window) per market & commodity
    for c in COMMODITIES:
        col = f"c_{c}"
        if col in clean.columns:
            roll_mean = clean.groupby("adm2_name")[col].transform(
                lambda s: s.rolling(6, min_periods=3).mean()
            )
            roll_std = clean.groupby("adm2_name")[col].transform(
                lambda s: s.rolling(6, min_periods=3).std()
            )
            clean[f"zscore_{c}"] = (clean[col] - roll_mean) / roll_std.replace(0, np.nan)
            clean[f"anomaly_{c}"] = (clean[f"zscore_{c}"].abs() > 2.5).astype(int)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT_PATH, index=False)
    print(f"[OK] Saved clean dataset -> {OUT_PATH} | Shape: {clean.shape}")


if __name__ == "__main__":
    preprocess()
