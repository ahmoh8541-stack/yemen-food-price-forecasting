from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "yemen_prices_clean.csv"
METRICS_PATH = BASE_DIR / "reports" / "model_comparison.csv"
FORECAST_PATH = BASE_DIR / "reports" / "forecast_6m.csv"

COMMODITIES = ["wheat", "wheat_flour", "rice", "sugar", "oil"]
TEST_MONTHS = 12       # Strict chronological holdout (last 12 months)
FORECAST_HORIZON = 6   # Next 6 months recursive forecast

FEATURE_COLS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "roll_mean_3",
    "roll_std_3",
    "month_sin",
    "month_cos",
]


def build_models() -> dict:
    return {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
        ),
    }


def make_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    g = df.sort_values("price_date").copy()
    for lag in [1, 2, 3, 6]:
        g[f"lag_{lag}"] = g[target_col].shift(lag)
    g["roll_mean_3"] = g[target_col].shift(1).rolling(3).mean()
    g["roll_std_3"] = g[target_col].shift(1).rolling(3).std()
    g["month_sin"] = np.sin(2 * np.pi * g["month"] / 12)
    g["month_cos"] = np.cos(2 * np.pi * g["month"] / 12)
    return g.dropna()


def forecast_next_months(
    series_df: pd.DataFrame,
    target_col: str,
    model,
    horizon: int = FORECAST_HORIZON,
) -> list[dict]:
    """Recursive multi-step forecast using only lagged values (no leakage)."""
    history = (
        series_df[["price_date", target_col]]
        .sort_values("price_date")
        .dropna()
        .copy()
    )
    history["price_date"] = pd.to_datetime(history["price_date"])
    prices = history[target_col].astype(float).tolist()
    last_date = history["price_date"].max()

    forecasts = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.DateOffset(months=step)
        month = int(next_date.month)

        lag_1 = prices[-1]
        lag_2 = prices[-2]
        lag_3 = prices[-3]
        lag_6 = prices[-6]

        last_three = np.array(prices[-3:], dtype=float)
        roll_mean_3 = float(np.mean(last_three))
        roll_std_3 = float(np.std(last_three, ddof=1)) if len(last_three) > 1 else 0.0

        row = pd.DataFrame(
            [
                {
                    "lag_1": lag_1,
                    "lag_2": lag_2,
                    "lag_3": lag_3,
                    "lag_6": lag_6,
                    "roll_mean_3": roll_mean_3,
                    "roll_std_3": roll_std_3,
                    "month_sin": float(np.sin(2 * np.pi * month / 12)),
                    "month_cos": float(np.cos(2 * np.pi * month / 12)),
                }
            ],
            columns=FEATURE_COLS,
        )

        pred_price = float(model.predict(row)[0])
        pred_price = max(0.0, pred_price)
        prices.append(pred_price)

        forecasts.append(
            {
                "forecast_date": next_date.strftime("%Y-%m-%d"),
                "horizon_month": step,
                "predicted_price": round(pred_price, 2),
            }
        )

    return forecasts


def train_and_forecast():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clean dataset not found at: {DATA_PATH}\n"
            "Run: python src/preprocess.py first."
        )

    df = pd.read_csv(DATA_PATH)
    df["price_date"] = pd.to_datetime(df["price_date"])
    avg_df = df[df["adm2_name"] == "Market Average"].copy()

    if avg_df.empty:
        raise ValueError("No rows found for adm2_name == 'Market Average'.")

    currency = (
        str(avg_df["currency"].dropna().iloc[0])
        if "currency" in avg_df.columns and not avg_df["currency"].dropna().empty
        else "LCU"
    )

    metrics_rows = []
    forecast_rows = []

    for commodity in COMMODITIES:
        target = f"c_{commodity}"
        if target not in avg_df.columns:
            continue

        feat_df = make_features(avg_df, target)
        split_date = feat_df["price_date"].max() - pd.DateOffset(months=TEST_MONTHS)
        train = feat_df[feat_df["price_date"] <= split_date]
        test = feat_df[feat_df["price_date"] > split_date]

        if train.empty or test.empty:
            continue

        X_train, y_train = train[FEATURE_COLS], train[target]
        X_test, y_test = test[FEATURE_COLS], test[target]

        models = build_models()
        commodity_results = []

        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            mae = float(mean_absolute_error(y_test, preds))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

            row = {
                "commodity": commodity,
                "model": name,
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
            }
            metrics_rows.append(row)
            commodity_results.append((rmse, name, model))

        # Refit best model on full historical feature set before 6-month forecast
        commodity_results.sort(key=lambda item: item[0])
        best_rmse, best_model_name, best_model = commodity_results[0]
        best_model.fit(feat_df[FEATURE_COLS], feat_df[target])

        horizon_preds = forecast_next_months(
            avg_df, target, best_model, horizon=FORECAST_HORIZON
        )
        for item in horizon_preds:
            forecast_rows.append(
                {
                    "market": "Market Average",
                    "commodity": commodity,
                    "best_model": best_model_name,
                    "best_model_rmse": round(best_rmse, 2),
                    "currency": currency,
                    "forecast_date": item["forecast_date"],
                    "horizon_month": item["horizon_month"],
                    "predicted_price": item["predicted_price"],
                }
            )

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(METRICS_PATH, index=False)

    forecast_df = pd.DataFrame(forecast_rows)
    forecast_df.to_csv(FORECAST_PATH, index=False)

    print(f"[OK] Saved model comparison -> {METRICS_PATH}")
    print(f"[OK] Saved 6-month forecast -> {FORECAST_PATH}")
    if not forecast_df.empty:
        print(forecast_df.head(12).to_string(index=False))


if __name__ == "__main__":
    train_and_forecast()
