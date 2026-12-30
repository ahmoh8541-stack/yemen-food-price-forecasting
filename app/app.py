from pathlib import Path
import io
import json
import math
import subprocess
import sys
import threading
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, Response, jsonify, render_template, request, url_for

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "yemen_prices_clean.csv"
METRICS_CSV = BASE_DIR / "reports" / "model_comparison.csv"
FORECAST_CSV = BASE_DIR / "reports" / "forecast_6m.csv"
PLOTS_DIR = BASE_DIR / "app" / "static" / "plots"

SRC_PREPROCESS = BASE_DIR / "src" / "preprocess.py"
_PREPROCESS_LOCK = threading.Lock()
_PREPROCESS_TRIED = False
DATA_SOURCE_STATUS = "missing"

app = Flask(__name__)

SUPPORTED_LANGS = ("ar", "en", "zh", "ru", "ko", "de", "es", "pt", "it")
RTL_LANGS = {"ar"}

LANG_NAMES = {
    "ar": "العربية",
    "en": "English",
    "zh": "中文",
    "ru": "Русский",
    "ko": "한국어",
    "de": "Deutsch",
    "es": "Español",
    "pt": "Português",
    "it": "Italiano",
}

BASE_EN = {
    "dir": "ltr",
    "title": "Yemen Food Price Intelligence Studio",
    "subtitle": "Multi-market benchmarking, rolling anomaly detection, 6-month scenarios & 9-language API (2009–2026)",
    "tab_overview": "Overview",
    "tab_markets": "Market Comparison",
    "tab_forecast": "Forecast & Scenarios",
    "tab_anomalies": "Anomalies & Export",
    "kpi_best_model": "Top Model (Avg. RMSE)",
    "kpi_anomalies": "Anomalies (|Z| > thresh)",
    "z_thresh": "Z Threshold",
    "audit_checked": "Checked Points",
    "audit_max_z": "Peak |Z|",
    "audit_closest": "Closest Date",
    "audit_none": "No anomalies detected above the selected Z threshold for this commodity and market.",
    "kpi_change_6m": "6M Projected Change",
    "kpi_latest_date": "Latest Data Point",
    "filter_title": "Advanced Controls & Filters",
    "commodity": "Commodity",
    "model": "Model",
    "market": "Primary Market",
    "compare_markets": "Compare Markets",
    "period": "Time Window",
    "horizon": "Horizon (Months)",
    "shock_pct": "Scenario Shock (%)",
    "confidence": "Confidence Band",
    "basket_units": "Monthly Basket Units",
    "weighting": "Ensemble Strategy",
    "weight_best": "Best Model (Min RMSE)",
    "weight_inv": "Inverse-RMSE Ensemble",
    "weight_eq": "Equal Average",
    "auto_heal": "Auto-Heal",
    "auto_heal_on": "Auto (Recommended)",
    "auto_heal_off": "Manual Only",
    "all": "All",
    "apply": "Update Analysis",
    "export_csv": "Export Forecast CSV",
    "export_json": "Export JSON",
    "table_title": "Model Benchmark Table (MAE & RMSE)",
    "table_note": "Sorted by RMSE (lower is better)",
    "status": "Rank",
    "best_badge": "Best",
    "forecast_table_title": "6-Month Ahead Forecast Table",
    "forecast_note": "Recursive Market Average forecast with scenario multiplier & confidence bands",
    "forecast_date": "Forecast Date",
    "horizon_month": "Horizon",
    "predicted_price": "Base Forecast",
    "scenario_price": "Scenario Price",
    "low_band": "Lower Band",
    "high_band": "Upper Band",
    "basket_cost": "Basket Cost",
    "best_model_col": "Model",
    "forecast_chart_title": "Forecast Trajectory (Base vs. Scenario & Bands)",
    "chart_title": "Historical Price Trend & Anomaly Detection",
    "multi_chart_title": "Cross-Market Price Comparison",
    "rmse_chart_title": "RMSE Comparison by Commodity & Model",
    "anomaly_log_title": "Top Detected Price Anomalies",
    "date_col": "Date",
    "price_col": "Close Price",
    "zscore_col": "Z-Score",
    "empty_metrics": "reports/model_comparison.csv not found yet. Run: python src/train_models.py",
    "empty_forecast": "reports/forecast_6m.csv not found yet. Run: python src/train_models.py",
    "empty_plot": "data/processed/yemen_prices_clean.csv not found yet. Run: python src/preprocess.py",
    "language": "Language",
    "theme_dark": "Dark",
    "theme_light": "Light",
    "presets": "Shock Presets",
    "preset_base": "Base (0%)",
    "preset_relief": "Relief (-15%)",
    "preset_shock": "Shock (+20%)",
    "preset_crisis": "Crisis (+40%)",
    "footer": "Academic Research Portfolio — Yemen Real Time Food Prices (YEM_2021_RTFP_v02_M)",
    "commodities": {
        "wheat": "Wheat",
        "wheat_flour": "Wheat Flour",
        "rice": "Rice",
        "sugar": "Sugar",
        "oil": "Vegetable Oil",
        "food_price_index": "Food Price Index",
    },
    "periods": {
        "all": "Full History (2009–2026)",
        "2015": "Since 2015",
        "2020": "Since 2020",
        "5y": "Last 5 Years",
    },
}

OVERRIDES = {
    "ar": {
        "dir": "rtl",
        "title": "منصة ذكاء أسعار الغذاء والتنبؤ — اليمن",
        "subtitle": "تحليل مقارن للأسواق، رصد الشذوذ الزمني، سيناريوهات 6 أشهر، و9 لغات | بيانات البنك الدولي (2009–2026)",
        "tab_overview": "نظرة عامة",
        "tab_markets": "مقارنة الأسواق",
        "tab_forecast": "التوقعات والسيناريوهات",
        "tab_anomalies": "سجل الشذوذ والتصدير",
        "kpi_best_model": "أفضل نموذج (متوسط RMSE)",
        "kpi_anomalies": "نقاط الشذوذ (|Z| > العتبة)",
        "z_thresh": "عتبة Z",
        "audit_checked": "القراءات المفحوصة",
        "audit_max_z": "أعلى |Z|",
        "audit_closest": "أقرب قراءة للعتبة",
        "audit_none": "لا توجد قفزات شاذة تتجاوز عتبة Z المختارة لهذه السلعة والسوق في الفترة المحددة.",
        "kpi_change_6m": "التغير المتوقع (6 أشهر)",
        "kpi_latest_date": "أحدث قراءة بيانات",
        "filter_title": "التحكم المتقدم والفلاتر",
        "commodity": "السلعة",
        "model": "النموذج",
        "market": "السوق الرئيسي",
        "compare_markets": "أسواق للمقارنة",
        "period": "الفترة الزمنية",
        "horizon": "أفق التنبؤ (أشهر)",
        "shock_pct": "سيناريو صدمة (%)",
        "confidence": "مستوى الثقة",
        "basket_units": "وحدات السلة الشهرية",
        "weighting": "استراتيجية التجميع",
        "weight_best": "الأفضل (أقل RMSE)",
        "weight_inv": "ترجيح عكسي لـ RMSE",
        "weight_eq": "متوسط متساوٍ",
        "auto_heal": "معالجة تلقائية",
        "auto_heal_on": "تلقائي (الأفضل)",
        "auto_heal_off": "يدوي فقط",
        "all": "الكل",
        "apply": "تحديث التحليل",
        "export_csv": "تصدير التوقعات CSV",
        "export_json": "تصدير JSON",
        "table_title": "مقارنة دقة النماذج التنبؤية (MAE و RMSE)",
        "table_note": "ترتيب تصاعدي حسب RMSE (الأقل أفضل)",
        "status": "التقييم",
        "best_badge": "الأفضل",
        "forecast_table_title": "جدول التوقعات المستقبلية (6 أشهر قادمة)",
        "forecast_note": "تنبؤ تكراري على Market Average مع السيناريو وفترات الثقة",
        "forecast_date": "تاريخ التوقع",
        "horizon_month": "الأفق",
        "predicted_price": "السعر المتوقع",
        "scenario_price": "سعر السيناريو",
        "low_band": "الحد الأدنى",
        "high_band": "الحد الأعلى",
        "basket_cost": "كلفة السلة",
        "best_model_col": "النموذج",
        "forecast_chart_title": "مسار التوقعات (أساسي مقابل السيناريو وفترات الثقة)",
        "chart_title": "حركة السعر التاريخي والشذوذ الزمني",
        "multi_chart_title": "مقارنة الأسعار بين الأسواق المختارة",
        "rmse_chart_title": "مقارنة RMSE بين النماذج لكل سلعة",
        "anomaly_log_title": "أحدث وأبرز القفزات السعرية الشاذة",
        "date_col": "التاريخ",
        "price_col": "سعر الإغلاق",
        "zscore_col": "Z-Score",
        "empty_metrics": "لم يتم العثور على reports/model_comparison.csv بعد. شغّل: python src/train_models.py",
        "empty_forecast": "لم يتم العثور على reports/forecast_6m.csv بعد. شغّل: python src/train_models.py",
        "empty_plot": "لم يتم العثور على data/processed/yemen_prices_clean.csv بعد. شغّل: python src/preprocess.py",
        "language": "اللغة",
        "theme_dark": "داكن",
        "theme_light": "فاتح",
        "presets": "سيناريوهات جاهزة",
        "preset_base": "الأساس (0%)",
        "preset_relief": "تحسن (-15%)",
        "preset_shock": "صدمة (+20%)",
        "preset_crisis": "أزمة (+40%)",
        "footer": "ملف بحثي أكاديمي — Yemen Real Time Food Prices (YEM_2021_RTFP_v02_M)",
        "commodities": {
            "wheat": "القمح (Wheat)",
            "wheat_flour": "دقيق القمح (Wheat Flour)",
            "rice": "الأرز (Rice)",
            "sugar": "السكر (Sugar)",
            "oil": "الزيت النباتي (Oil)",
            "food_price_index": "مؤشر الغذاء (FPI)",
        },
        "periods": {
            "all": "كامل السلسلة (2009–2026)",
            "2015": "منذ 2015",
            "2020": "منذ 2020",
            "5y": "آخر 5 سنوات",
        },
    },
    "zh": {
        "title": "也门粮价智能分析与预测平台",
        "subtitle": "多市场对比、滚动异常检测、6个月情景模拟与9语支持（2009–2026）",
        "tab_overview": "概览",
        "tab_markets": "市场对比",
        "tab_forecast": "预测与情景",
        "tab_anomalies": "异常与导出",
        "apply": "更新分析",
        "export_csv": "导出 CSV",
        "export_json": "导出 JSON",
        "theme_dark": "深色",
        "theme_light": "浅色",
    },
    "ru": {
        "title": "Платформа анализа и прогноза цен на продовольствие — Йемен",
        "subtitle": "Сравнение рынков, детекция аномалий, сценарии на 6 месяцев и 9 языков (2009–2026)",
        "tab_overview": "Обзор",
        "tab_markets": "Сравнение рынков",
        "tab_forecast": "Прогноз и сценарии",
        "tab_anomalies": "Аномалии и экспорт",
        "apply": "Обновить анализ",
        "export_csv": "Экспорт CSV",
        "export_json": "Экспорт JSON",
        "theme_dark": "Тёмная",
        "theme_light": "Светлая",
    },
    "ko": {
        "title": "예멘 식량 가격 인텔리전스 및 예측 플랫폼",
        "subtitle": "시장 비교, 이상치 탐지, 6개월 시나리오 및 9개 언어 지원 (2009–2026)",
        "tab_overview": "개요",
        "tab_markets": "시장 비교",
        "tab_forecast": "예측 및 시나리오",
        "tab_anomalies": "이상치 및 내보내기",
        "apply": "분석 업데이트",
        "export_csv": "CSV 내보내기",
        "export_json": "JSON 내보내기",
        "theme_dark": "다크",
        "theme_light": "라이트",
    },
    "de": {
        "title": "Jemen Lebensmittelpreis-Intelligenzplattform",
        "subtitle": "Marktvergleich, Anomalieerkennung, 6-Monats-Szenarien & 9 Sprachen (2009–2026)",
        "tab_overview": "Übersicht",
        "tab_markets": "Marktvergleich",
        "tab_forecast": "Prognose & Szenarien",
        "tab_anomalies": "Anomalien & Export",
        "apply": "Analyse aktualisieren",
        "export_csv": "CSV exportieren",
        "export_json": "JSON exportieren",
        "theme_dark": "Dunkel",
        "theme_light": "Hell",
    },
    "es": {
        "title": "Plataforma de Inteligencia de Precios Alimentarios — Yemen",
        "subtitle": "Comparación de mercados, anomalías, escenarios a 6 meses y 9 idiomas (2009–2026)",
        "tab_overview": "Resumen",
        "tab_markets": "Comparación de Mercados",
        "tab_forecast": "Pronóstico y Escenarios",
        "tab_anomalies": "Anomalías y Exportación",
        "apply": "Actualizar Análisis",
        "export_csv": "Exportar CSV",
        "export_json": "Exportar JSON",
        "theme_dark": "Oscuro",
        "theme_light": "Claro",
    },
    "pt": {
        "title": "Plataforma de Inteligência de Preços Alimentares — Iêmen",
        "subtitle": "Comparação de mercados, anomalias, cenários de 6 meses e 9 idiomas (2009–2026)",
        "tab_overview": "Visão Geral",
        "tab_markets": "Comparação de Mercados",
        "tab_forecast": "Previsão e Cenários",
        "tab_anomalies": "Anomalias e Exportação",
        "apply": "Atualizar Análise",
        "export_csv": "Exportar CSV",
        "export_json": "Exportar JSON",
        "theme_dark": "Escuro",
        "theme_light": "Claro",
    },
    "it": {
        "title": "Piattaforma di Intelligence Prezzi Alimentari — Yemen",
        "subtitle": "Confronto mercati, anomalie, scenari a 6 mesi e 9 lingue (2009–2026)",
        "tab_overview": "Panoramica",
        "tab_markets": "Confronto Mercati",
        "tab_forecast": "Previsioni e Scenari",
        "tab_anomalies": "Anomalie ed Esportazione",
        "apply": "Aggiorna Analisi",
        "export_csv": "Esporta CSV",
        "export_json": "Esporta JSON",
        "theme_dark": "Scuro",
        "theme_light": "Chiaro",
    },
}


def get_translations(lang: str) -> dict:
    lang = lang if lang in SUPPORTED_LANGS else "ar"
    t = dict(BASE_EN)
    ov = OVERRIDES.get(lang, {})
    for k, v in ov.items():
        if isinstance(v, dict) and isinstance(t.get(k), dict):
            merged = dict(t[k])
            merged.update(v)
            t[k] = merged
        else:
            t[k] = v
    t["dir"] = "rtl" if lang in RTL_LANGS else "ltr"
    return t


def load_metrics() -> pd.DataFrame:
    if not METRICS_CSV.exists():
        return pd.DataFrame(columns=["commodity", "model", "MAE", "RMSE"])
    df = pd.read_csv(METRICS_CSV)
    df["MAE"] = pd.to_numeric(df["MAE"], errors="coerce")
    df["RMSE"] = pd.to_numeric(df["RMSE"], errors="coerce")
    return df.dropna(subset=["RMSE"])


def load_forecasts() -> pd.DataFrame:
    if not FORECAST_CSV.exists():
        return pd.DataFrame(
            columns=[
                "market",
                "commodity",
                "best_model",
                "best_model_rmse",
                "currency",
                "forecast_date",
                "horizon_month",
                "predicted_price",
            ]
        )
    df = pd.read_csv(FORECAST_CSV)
    df["forecast_date"] = pd.to_datetime(df["forecast_date"], errors="coerce")
    df["predicted_price"] = pd.to_numeric(df["predicted_price"], errors="coerce")
    df["horizon_month"] = pd.to_numeric(df["horizon_month"], errors="coerce")
    return df.dropna(subset=["forecast_date", "predicted_price"])


def ensure_clean_data(auto_heal: bool = True) -> Path | None:
    global _PREPROCESS_TRIED, DATA_SOURCE_STATUS

    if CLEAN_CSV.exists() and CLEAN_CSV.stat().st_size > 0:
        DATA_SOURCE_STATUS = "processed_csv"
        return CLEAN_CSV

    if not auto_heal or not SRC_PREPROCESS.exists():
        DATA_SOURCE_STATUS = "missing"
        return None

    with _PREPROCESS_LOCK:
        if CLEAN_CSV.exists() and CLEAN_CSV.stat().st_size > 0:
            DATA_SOURCE_STATUS = "processed_csv"
            return CLEAN_CSV

        if _PREPROCESS_TRIED:
            DATA_SOURCE_STATUS = "fallback_reports"
            return None

        _PREPROCESS_TRIED = True
        try:
            proc = subprocess.run(
                [sys.executable, str(SRC_PREPROCESS)],
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and CLEAN_CSV.exists() and CLEAN_CSV.stat().st_size > 0:
                DATA_SOURCE_STATUS = "auto_preprocessed"
                return CLEAN_CSV
        except Exception:
            pass

    DATA_SOURCE_STATUS = "fallback_reports"
    return None


def load_clean_data(auto_heal: bool = True) -> pd.DataFrame:
    path = ensure_clean_data(auto_heal=auto_heal)
    if path is None:
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["price_date"] = pd.to_datetime(df["price_date"], errors="coerce")
    return df.dropna(subset=["price_date"])


def filter_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    if df.empty or period == "all":
        return df
    max_date = df["price_date"].max()
    if period == "2015":
        return df[df["price_date"] >= pd.Timestamp("2015-01-01")]
    if period == "2020":
        return df[df["price_date"] >= pd.Timestamp("2020-01-01")]
    if period == "5y":
        return df[df["price_date"] >= (max_date - pd.DateOffset(years=5))]
    return df



def cleanup_old_plots(max_files: int = 30) -> None:
    if not PLOTS_DIR.exists():
        return
    pngs = sorted(PLOTS_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old_file in pngs[max_files:]:
        try:
            old_file.unlink()
        except OSError:
            pass

def _style_axis(ax, fig, theme: str):
    is_dark = theme == "dark"
    bg = "#131c31" if is_dark else "#ffffff"
    fg = "#e2e8f0" if is_dark else "#0f172a"
    grid = "#26334d" if is_dark else "#e2e8f0"

    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.tick_params(colors=fg, labelsize=9)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.title.set_color(fg)
    for spine in ax.spines.values():
        spine.set_color(grid)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.7, color=grid)
    return fg, bg, grid


def build_price_plot(df: pd.DataFrame, market: str, commodity: str, period: str, theme: str, z_thresh: float = 2.5) -> str | None:
    if df.empty:
        return None
    price_col = f"c_{commodity}"
    anom_col = f"anomaly_{commodity}"
    if price_col not in df.columns:
        return None

    sub = filter_period(df[df["adm2_name"] == market], period).sort_values("price_date")
    if sub.empty:
        return None

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_market = market.lower().replace(" ", "_").replace("'", "")
    cleanup_old_plots()
    z_tag = str(z_thresh).replace(".", "p")
    out_file = PLOTS_DIR / f"{safe_market}_{commodity}_{period}_z{z_tag}_{theme}.png"

    fig, ax = plt.subplots(figsize=(10.8, 4.2))
    fg, bg, grid = _style_axis(ax, fig, theme)

    line_color = "#38bdf8" if theme == "dark" else "#0284c7"
    ax.plot(sub["price_date"], sub[price_col], color=line_color, linewidth=2.1, label=f"Close ({commodity})")
    ax.fill_between(sub["price_date"], sub[price_col], color=line_color, alpha=0.10)

    z_col = f"zscore_{commodity}"
    if z_col in sub.columns:
        z_vals = pd.to_numeric(sub[z_col], errors="coerce").abs()
        anomalies = sub[z_vals > z_thresh]
        if not anomalies.empty:
            ax.scatter(
                anomalies["price_date"],
                anomalies[price_col],
                color="#f43f5e",
                s=34,
                zorder=5,
                edgecolor="#ffffff",
                linewidth=0.5,
                label=f"Anomaly (|Z| > {z_thresh})",
            )
    elif anom_col in sub.columns:
        anomalies = sub[sub[anom_col] == 1]
        if not anomalies.empty:
            ax.scatter(
                anomalies["price_date"],
                anomalies[price_col],
                color="#f43f5e",
                s=34,
                zorder=5,
                edgecolor="#ffffff",
                linewidth=0.5,
                label=f"Anomaly (|Z| > {z_thresh})",
            )

    ax.set_title(f"{commodity.upper()}  •  {market} ({period})", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (LCU)")
    legend = ax.legend(facecolor=bg, edgecolor=grid, fontsize=9)
    for text in legend.get_texts():
        text.set_color(fg)

    fig.tight_layout()
    fig.savefig(out_file, dpi=150, facecolor=bg)
    plt.close(fig)
    return url_for("static", filename=f"plots/{out_file.name}")


def build_multi_market_plot(df: pd.DataFrame, markets: list[str], commodity: str, period: str, theme: str) -> str | None:
    if df.empty or not markets:
        return None
    price_col = f"c_{commodity}"
    if price_col not in df.columns:
        return None

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_".join(m.lower().replace(" ", "").replace("'", "")[:6] for m in markets[:4])
    out_file = PLOTS_DIR / f"multi_{tag}_{commodity}_{period}_{theme}.png"

    fig, ax = plt.subplots(figsize=(10.8, 4.3))
    fg, bg, grid = _style_axis(ax, fig, theme)

    palette = ["#38bdf8", "#34d399", "#f59e0b", "#c084fc"]
    plotted = 0
    for idx, mk in enumerate(markets[:4]):
        sub = filter_period(df[df["adm2_name"] == mk], period).sort_values("price_date")
        if sub.empty:
            continue
        ax.plot(sub["price_date"], sub[price_col], linewidth=2.0, color=palette[idx % len(palette)], label=mk)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    ax.set_title(f"Cross-Market Comparison: {commodity.upper()}", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (LCU)")
    legend = ax.legend(facecolor=bg, edgecolor=grid, fontsize=9)
    for text in legend.get_texts():
        text.set_color(fg)

    fig.tight_layout()
    fig.savefig(out_file, dpi=150, facecolor=bg)
    plt.close(fig)
    return url_for("static", filename=f"plots/{out_file.name}")


def build_forecast_plot(forecast_rows: list[dict], commodity: str, shock_pct: float, theme: str) -> str | None:
    if not forecast_rows:
        return None

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PLOTS_DIR / f"forecast_{commodity}_{shock_pct}_{len(forecast_rows)}_{theme}.png"

    dates = pd.to_datetime([r["forecast_date_str"] for r in forecast_rows])
    base = [r["predicted_price"] for r in forecast_rows]
    scen = [r["scenario_price"] for r in forecast_rows]
    low = [r["low_band"] for r in forecast_rows]
    high = [r["high_band"] for r in forecast_rows]
    currency = forecast_rows[0].get("currency", "LCU")

    fig, ax = plt.subplots(figsize=(10.8, 4.1))
    fg, bg, grid = _style_axis(ax, fig, theme)

    base_color = "#34d399" if theme == "dark" else "#059669"
    scen_color = "#f59e0b" if theme == "dark" else "#d97706"
    band_color = "#38bdf8" if theme == "dark" else "#0284c7"

    ax.fill_between(dates, low, high, color=band_color, alpha=0.16, label="Confidence Band")
    ax.plot(dates, base, color=base_color, linewidth=2.2, linestyle="--", marker="o", label="Base Forecast")
    if abs(shock_pct) > 1e-9:
        ax.plot(dates, scen, color=scen_color, linewidth=2.3, linestyle="-.", marker="s", label=f"Scenario ({shock_pct:+.0f}%)")

    ax.set_title(f"Forecast Trajectory: {commodity.upper()} (Market Average)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Forecast Date")
    ax.set_ylabel(f"Price ({currency})")
    legend = ax.legend(facecolor=bg, edgecolor=grid, fontsize=9)
    for text in legend.get_texts():
        text.set_color(fg)

    fig.tight_layout()
    fig.savefig(out_file, dpi=150, facecolor=bg)
    plt.close(fig)
    return url_for("static", filename=f"plots/{out_file.name}")


def build_rmse_bar_plot(metrics_df: pd.DataFrame, theme: str) -> str | None:
    if metrics_df.empty:
        return None
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PLOTS_DIR / f"rmse_comparison_{theme}.png"

    pivot = metrics_df.pivot(index="commodity", columns="model", values="RMSE")
    fig, ax = plt.subplots(figsize=(10.8, 4.0))
    fg, bg, grid = _style_axis(ax, fig, theme)

    colors = ["#38bdf8", "#818cf8", "#34d399"] if theme == "dark" else ["#0284c7", "#4f46e5", "#059669"]
    pivot.plot(kind="bar", ax=ax, width=0.72, color=colors[: len(pivot.columns)], edgecolor="none")

    ax.set_title("RMSE Comparison by Commodity & Model", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Commodity")
    ax.set_ylabel("RMSE (lower is better)")
    plt.xticks(rotation=12, color=fg)
    legend = ax.legend(title="Model", facecolor=bg, edgecolor=grid, fontsize=9)
    legend.get_title().set_color(fg)
    for text in legend.get_texts():
        text.set_color(fg)

    fig.tight_layout()
    fig.savefig(out_file, dpi=150, facecolor=bg)
    plt.close(fig)
    return url_for("static", filename=f"plots/{out_file.name}")


def _compute_ensemble_factor(metrics_df: pd.DataFrame, commodity: str, weighting: str) -> float:
    if metrics_df.empty or weighting == "best":
        return 1.0
    sub = metrics_df[metrics_df["commodity"] == commodity]
    if sub.empty:
        sub = metrics_df
    rmses = sub["RMSE"].clip(lower=1e-6).to_numpy(dtype=float)
    best_rmse = float(np.min(rmses))
    if weighting == "inv":
        inv = 1.0 / rmses
        weights = inv / np.sum(inv)
        eff_rmse = float(np.sum(weights * rmses))
    else:
        eff_rmse = float(np.mean(rmses))
    ratio = eff_rmse / max(best_rmse, 1e-6)
    return float(np.clip(1.0 + (ratio - 1.0) * 0.15, 0.94, 1.06))


def _build_forecast_rows(
    forecast_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    selected_commodity: str,
    selected_model: str,
    horizon: int,
    shock_pct: float,
    conf_level: float,
    basket_units: float,
    weighting: str,
) -> list[dict]:
    if forecast_df.empty:
        return []

    filtered = forecast_df.copy()
    if selected_commodity != "all":
        filtered = filtered[filtered["commodity"] == selected_commodity]
    if selected_model != "all" and "best_model" in filtered.columns:
        filtered = filtered[filtered["best_model"] == selected_model]

    if filtered.empty:
        return []

    z_score = 1.96 if conf_level >= 0.9 else 1.28
    rows = []

    for comm, grp in filtered.groupby("commodity"):
        grp = grp.sort_values("forecast_date")
        currency = str(grp["currency"].iloc[0]) if "currency" in grp.columns else "LCU"
        base_model = str(grp["best_model"].iloc[0]) if "best_model" in grp.columns else "Best"
        factor = _compute_ensemble_factor(metrics_df, comm, weighting)

        rel_sigma = 0.06
        if not clean_df.empty and f"c_{comm}" in clean_df.columns:
            hist_vals = pd.to_numeric(
                clean_df[clean_df["adm2_name"] == "Market Average"][f"c_{comm}"], errors="coerce"
            ).dropna()
            if not hist_vals.empty and abs(float(hist_vals.mean())) > 1e-9:
                rel_sigma = max(float(hist_vals.std() / hist_vals.mean()) * 0.35, 0.04)

        points = list(zip(grp["forecast_date"].tolist(), grp["predicted_price"].astype(float).tolist()))
        last_dt, last_val = points[-1]
        growth = (last_val / max(points[0][1], 1e-6)) ** (1.0 / max(len(points) - 1, 1)) - 1.0
        growth = float(np.clip(growth, -0.05, 0.08))

        ext = list(points)
        for extra in range(1, max(0, horizon - len(points)) + 1):
            ext.append((last_dt + pd.DateOffset(months=extra), ext[-1][1] * (1.0 + growth)))

        for step, (dt, raw_price) in enumerate(ext[:horizon], start=1):
            base_price = raw_price * factor
            scen_price = base_price * (1.0 + shock_pct / 100.0)
            margin = scen_price * rel_sigma * math.sqrt(step) * (z_score / 1.96)
            low_band = max(0.0, scen_price - margin)
            high_band = scen_price + margin
            rows.append(
                {
                    "commodity": comm,
                    "forecast_date_str": dt.strftime("%Y-%m-%d"),
                    "horizon_month_int": step,
                    "predicted_price": round(base_price, 2),
                    "scenario_price": round(scen_price, 2),
                    "low_band": round(low_band, 2),
                    "high_band": round(high_band, 2),
                    "basket_cost": round(scen_price * basket_units, 2),
                    "currency": currency,
                    "best_model": base_model if weighting == "best" else f"{base_model} ({weighting})",
                }
            )

    rows.sort(key=lambda r: (r["commodity"], r["forecast_date_str"]))
    return rows


def _parse_controls():
    selected_commodity = request.args.get("commodity", "all")
    selected_model = request.args.get("model", "all")
    selected_market = request.args.get("market", "Market Average")
    period = request.args.get("period", "all")
    if period not in ("all", "2015", "2020", "5y"):
        period = "all"

    try:
        horizon = int(request.args.get("horizon", "6"))
    except ValueError:
        horizon = 6
    horizon = max(1, min(12, horizon))

    try:
        shock_pct = float(request.args.get("shock", "0") or 0)
    except ValueError:
        shock_pct = 0.0
    shock_pct = max(-50.0, min(100.0, shock_pct))

    try:
        conf_level = float(request.args.get("conf", "0.95"))
    except ValueError:
        conf_level = 0.95
    conf_level = 0.95 if conf_level >= 0.9 else 0.80

    try:
        basket_units = float(request.args.get("basket", "10"))
    except ValueError:
        basket_units = 10.0
    basket_units = max(1.0, min(1000.0, basket_units))

    weighting = request.args.get("weighting", "best")
    if weighting not in ("best", "inv", "eq"):
        weighting = "best"

    auto_heal = request.args.get("auto_heal", "1") in ("1", "true", "on", "yes")

    try:
        z_thresh = float(request.args.get("z_thresh", "2.5"))
    except ValueError:
        z_thresh = 2.5
    z_thresh = round(max(1.5, min(4.0, z_thresh)), 2)

    return (
        selected_commodity,
        selected_model,
        selected_market,
        period,
        horizon,
        shock_pct,
        conf_level,
        basket_units,
        weighting,
        auto_heal,
        z_thresh,
    )


@app.route("/api/analytics")
def api_analytics():
    metrics_df = load_metrics()
    forecast_df = load_forecasts()
    (
        selected_commodity,
        selected_model,
        selected_market,
        period,
        horizon,
        shock_pct,
        conf_level,
        basket_units,
        weighting,
        auto_heal,
        z_thresh,
    ) = _parse_controls()
    clean_df = load_clean_data(auto_heal=auto_heal)

    forecast_rows = _build_forecast_rows(
        forecast_df, metrics_df, clean_df, selected_commodity, selected_model,
        horizon, shock_pct, conf_level, basket_units, weighting
    )
    return jsonify({
        "commodity": selected_commodity,
        "market": selected_market,
        "period": period,
        "horizon": horizon,
        "shock_pct": shock_pct,
        "conf_level": conf_level,
        "basket_units": basket_units,
        "weighting": weighting,
        "auto_heal": auto_heal,
        "z_thresh": z_thresh,
        "data_source_status": DATA_SOURCE_STATUS,
        "forecast_rows": forecast_rows,
    })


@app.route("/export/forecast.csv")
def export_forecast_csv():
    metrics_df = load_metrics()
    forecast_df = load_forecasts()
    (
        selected_commodity,
        selected_model,
        _,
        _,
        horizon,
        shock_pct,
        conf_level,
        basket_units,
        weighting,
        auto_heal,
        z_thresh,
    ) = _parse_controls()
    clean_df = load_clean_data(auto_heal=auto_heal)

    rows = _build_forecast_rows(
        forecast_df, metrics_df, clean_df, selected_commodity, selected_model,
        horizon, shock_pct, conf_level, basket_units, weighting
    )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=forecast_scenario.csv"},
    )


@app.route("/export/forecast.json")
def export_forecast_json():
    metrics_df = load_metrics()
    forecast_df = load_forecasts()
    (
        selected_commodity,
        selected_model,
        _,
        _,
        horizon,
        shock_pct,
        conf_level,
        basket_units,
        weighting,
        auto_heal,
        z_thresh,
    ) = _parse_controls()
    clean_df = load_clean_data(auto_heal=auto_heal)

    rows = _build_forecast_rows(
        forecast_df, metrics_df, clean_df, selected_commodity, selected_model,
        horizon, shock_pct, conf_level, basket_units, weighting
    )
    return Response(
        json.dumps({"data_source_status": DATA_SOURCE_STATUS, "rows": rows}, ensure_ascii=False, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment; filename=forecast_scenario.json"},
    )


@app.route("/")
def index():
    lang = request.args.get("lang", "ar")
    if lang not in SUPPORTED_LANGS:
        lang = "ar"
    theme = request.args.get("theme", "dark")
    if theme not in ("dark", "light"):
        theme = "dark"
    tab = request.args.get("tab", "overview")
    if tab not in ("overview", "markets", "forecast", "anomalies"):
        tab = "overview"

    t = get_translations(lang)
    next_theme = "light" if theme == "dark" else "dark"

    metrics_df = load_metrics()
    forecast_df = load_forecasts()
    (
        selected_commodity,
        selected_model,
        selected_market,
        period,
        horizon,
        shock_pct,
        conf_level,
        basket_units,
        weighting,
        auto_heal,
        z_thresh,
    ) = _parse_controls()
    clean_df = load_clean_data(auto_heal=auto_heal)

    commodities = sorted(metrics_df["commodity"].dropna().unique().tolist()) if not metrics_df.empty else []
    if not commodities and not forecast_df.empty:
        commodities = sorted(forecast_df["commodity"].dropna().unique().tolist())
    models = sorted(metrics_df["model"].dropna().unique().tolist()) if not metrics_df.empty else []

    markets = ["Market Average"]
    latest_date = "—"
    if not clean_df.empty:
        found_markets = sorted(clean_df["adm2_name"].dropna().unique().tolist())
        if found_markets:
            markets = found_markets
        latest_date = str(clean_df["price_date"].max().strftime("%Y-%m"))

    compare_markets = request.args.getlist("compare_markets")
    if not compare_markets:
        compare_markets = [m for m in ["Market Average", "Aden", "Hadramaut", "Taizz"] if m in markets] or markets[:3]

    avg_best_model = "—"
    if not metrics_df.empty:
        avg_best_model = metrics_df.groupby("model")["RMSE"].mean().sort_values().index[0]

    filtered_metrics = metrics_df.copy()
    if selected_commodity != "all" and not filtered_metrics.empty:
        filtered_metrics = filtered_metrics[filtered_metrics["commodity"] == selected_commodity]
    if selected_model != "all" and not filtered_metrics.empty:
        filtered_metrics = filtered_metrics[filtered_metrics["model"] == selected_model]

    best_by_commodity = {}
    if not metrics_df.empty:
        for comm, grp in metrics_df.groupby("commodity"):
            best_row = grp.sort_values("RMSE").iloc[0]
            best_by_commodity[comm] = (best_row["model"], best_row["RMSE"])

    plot_commodity = selected_commodity if selected_commodity != "all" else (commodities[0] if commodities else "wheat")

    forecast_rows = _build_forecast_rows(
        forecast_df, metrics_df, clean_df, selected_commodity, selected_model,
        horizon, shock_pct, conf_level, basket_units, weighting
    )

    change_6m_str = "—"
    sub_c = [r for r in forecast_rows if r["commodity"] == plot_commodity]
    if not clean_df.empty and f"c_{plot_commodity}" in clean_df.columns and sub_c:
        base_last = clean_df[clean_df["adm2_name"] == "Market Average"].sort_values("price_date")[f"c_{plot_commodity}"].dropna()
        if not base_last.empty:
            pct = ((sub_c[-1]["scenario_price"] - float(base_last.iloc[-1])) / float(base_last.iloc[-1])) * 100.0
            change_6m_str = f"{pct:+.1f}%"

    anomaly_count = 0
    anomaly_rows = []
    anomaly_audit = {
        "checked_points": 0,
        "max_abs_z": None,
        "closest_date": "—",
        "closest_z": None,
    }
    anom_col = f"anomaly_{plot_commodity}"
    z_col = f"zscore_{plot_commodity}"
    p_col = f"c_{plot_commodity}"
    if not clean_df.empty and p_col in clean_df.columns:
        sub_m = filter_period(clean_df[clean_df["adm2_name"] == selected_market], period).copy()
        anomaly_audit["checked_points"] = int(sub_m[p_col].notna().sum())
        if z_col in sub_m.columns:
            z_series = pd.to_numeric(sub_m[z_col], errors="coerce")
            sub_m["abs_z"] = z_series.abs()
            valid_z = sub_m.dropna(subset=["abs_z"])
            if not valid_z.empty:
                peak_row = valid_z.sort_values("abs_z", ascending=False).iloc[0]
                anomaly_audit["max_abs_z"] = round(float(peak_row["abs_z"]), 2)
                anomaly_audit["closest_date"] = peak_row["price_date"].strftime("%Y-%m-%d")
                anomaly_audit["closest_z"] = round(float(peak_row[z_col]), 2)
                anom_sub = valid_z[valid_z["abs_z"] > z_thresh].copy()
                anomaly_count = int(len(anom_sub))
                top_anom = anom_sub.sort_values("abs_z", ascending=False).head(25)
                for _, r in top_anom.iterrows():
                    anomaly_rows.append(
                        {
                            "date": r["price_date"].strftime("%Y-%m-%d"),
                            "price": round(float(r[p_col]), 2),
                            "zscore": round(float(r[z_col]), 2),
                        }
                    )
            elif anom_col in sub_m.columns:
                anom_sub = sub_m[sub_m[anom_col] == 1].copy()
                anomaly_count = int(len(anom_sub))

    plot_url = build_price_plot(clean_df, selected_market, plot_commodity, period, theme, z_thresh=z_thresh)
    multi_plot_url = build_multi_market_plot(clean_df, compare_markets, plot_commodity, period, theme)
    forecast_plot_url = build_forecast_plot(sub_c, plot_commodity, shock_pct, theme)
    rmse_plot_url = build_rmse_bar_plot(metrics_df, theme)

    rows = filtered_metrics.sort_values(["commodity", "RMSE"]).to_dict(orient="records") if not filtered_metrics.empty else []

    return render_template(
        "index.html",
        lang=lang,
        supported_langs=SUPPORTED_LANGS,
        langs=LANG_NAMES,
        next_theme=next_theme,
        theme=theme,
        tab=tab,
        t=t,
        rows=rows,
        forecast_rows=forecast_rows,
        anomaly_rows=anomaly_rows,
        commodities=commodities,
        models=models,
        markets=markets,
        compare_markets=compare_markets,
        selected_commodity=selected_commodity,
        selected_model=selected_model,
        selected_market=selected_market,
        period=period,
        horizon=horizon,
        shock_pct=shock_pct,
        conf_level=conf_level,
        basket_units=basket_units,
        weighting=weighting,
        auto_heal=auto_heal,
        z_thresh=z_thresh,
        anomaly_audit=anomaly_audit,
        data_source_status=DATA_SOURCE_STATUS,
        best_by_commodity=best_by_commodity,
        avg_best_model=avg_best_model,
        anomaly_count=anomaly_count,
        change_6m_str=change_6m_str,
        latest_date=latest_date,
        plot_url=plot_url,
        multi_plot_url=multi_plot_url,
        forecast_plot_url=forecast_plot_url,
        rmse_plot_url=rmse_plot_url,
        plot_commodity=plot_commodity,
        has_metrics=not metrics_df.empty,
        has_forecasts=not forecast_df.empty,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
