import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.app import app, _build_forecast_rows, _parse_controls


def test_parse_controls_defaults():
    with app.test_request_context("/"):
        vals = _parse_controls()
        assert vals[0] == "all"
        assert vals[4] == 6
        assert vals[9] is True
        assert vals[10] == 2.5


def test_parse_controls_custom_z_and_auto_heal():
    with app.test_request_context("/?commodity=oil&z_thresh=3.0&auto_heal=0&shock=20&horizon=4"):
        vals = _parse_controls()
        assert vals[0] == "oil"
        assert vals[4] == 4
        assert vals[5] == 20.0
        assert vals[9] is False
        assert vals[10] == 3.0


def test_build_forecast_rows_scenario_multiplier():
    forecast_df = pd.DataFrame({
        "market": ["Market Average", "Market Average"],
        "commodity": ["wheat", "wheat"],
        "best_model": ["ARIMA", "ARIMA"],
        "best_model_rmse": [10.0, 10.0],
        "currency": ["YER", "YER"],
        "forecast_date": pd.to_datetime(["2026-07-01", "2026-08-01"]),
        "horizon_month": [1, 2],
        "predicted_price": [100.0, 105.0],
    })
    rows = _build_forecast_rows(
        forecast_df, pd.DataFrame(), pd.DataFrame(),
        "wheat", "all", horizon=2, shock_pct=20.0, conf_level=0.95, basket_units=10.0, weighting="best"
    )
    assert len(rows) == 2
    assert rows[0]["scenario_price"] == 120.0
    assert rows[0]["basket_cost"] == 1200.0


def test_api_analytics_route():
    client = app.test_client()
    resp = client.get("/api/analytics?commodity=oil&z_thresh=2.0&auto_heal=0")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["z_thresh"] == 2.0
    assert data["auto_heal"] is False
    assert "data_source_status" in data
