import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from shiny import App, ui, render, reactive

PROJECT_ROOT  = Path(__file__).parent.parent
HOURLY_PATH   = PROJECT_ROOT / "data" / "processed" / "hourly.parquet"
PRED_PATH     = PROJECT_ROOT / "data" / "processed" / "predictions.parquet"
TEST_SITE_IDS = [142, 144]
BLUE          = "#2166ac"
DAY_NAMES     = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_CAP  = "font-size:0.80em; color:#555; font-style:italic; margin-top:4px; line-height:1.5;"
_NOTE = "font-size:0.82em; color:#555; line-height:1.5; margin-top:4px;"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
    "axes.titlesize": 9, "axes.titlepad": 5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 110, "legend.framealpha": 0.85, "legend.fontsize": 7,
})


def load_data():
    if not HOURLY_PATH.exists():
        return None
    df = pd.read_parquet(HOURLY_PATH)
    # Keep only cyclists.
    df = df.loc[df["transport_type"] == "FIETSERS"].copy()
    if "site_id" in df.columns:
        df = df.loc[~df["site_id"].isin(TEST_SITE_IDS)].copy()
    df["timestamp_hour"] = pd.to_datetime(df["timestamp_hour"])
    df["hour"]      = df["timestamp_hour"].dt.hour
    df["dayofweek"] = df["timestamp_hour"].dt.dayofweek
    df["date"]      = df["timestamp_hour"].dt.date
    for col in ["municipality", "site_name", "richting"]:
        df[col] = df[col].astype("object").fillna("Unknown").astype(str)
    return df

DF = load_data()

def load_predictions():
    if not PRED_PATH.exists():
        return None
    try:
        pred = pd.read_parquet(PRED_PATH)
    except Exception:
        return None
    if all(c in pred.columns for c in ["timestamp_hour","actual_count","predicted_count"]):
        pred = pred.rename(columns={"actual_count":"actual","predicted_count":"predicted"})
    elif not all(c in pred.columns for c in ["timestamp_hour","actual","predicted"]):
        return None
    pred["timestamp_hour"] = pd.to_datetime(pred["timestamp_hour"])
    if "transport_type" in pred.columns:
        pred = pred[pred["transport_type"] == "FIETSERS"]
    return pred

PRED_DF = load_predictions()

# Pre-aggregate to daily means at startup so plots never operate on millions of rows.
# Metrics (MAE/RMSE) still use PRED_DF (full hourly data).
def _make_pred_daily(df):
    if df is None or df.empty:
        return None
    daily = (
        df.groupby(df["timestamp_hour"].dt.date)[["actual", "predicted"]]
          .mean().reset_index()
    )
    daily["timestamp_hour"] = pd.to_datetime(daily["timestamp_hour"])
    if "municipality" in df.columns:
        muni_map = df.groupby(df["timestamp_hour"].dt.date)["municipality"].first()
        daily["municipality"] = daily["timestamp_hour"].dt.date.map(muni_map)
    return daily

PRED_DAILY = _make_pred_daily(PRED_DF)

_munis = (["All"] + sorted(DF["municipality"].unique())) if DF is not None else ["All"]

def _sep():
    return ui.tags.div(
        style="height:14px; border-top:1px solid #f0f0f0; margin:0 0 14px 0;"
    )

def _cap(text):
    return ui.p(text, style=_CAP)

def _small(widget):
    return ui.tags.div(widget, style="font-size:0.85em;")

def _monthly_avg_per_sensor(df):
    m = (
        df.groupby(df["timestamp_hour"].dt.to_period("M"))
          .agg(active=("site_id", "nunique"), total=("count", "sum"))
          .assign(avg=lambda d: d["total"] / d["active"])
    )
    m.index = m.index.to_timestamp()
    return m["avg"]

app_ui = ui.page_navbar(

    ui.nav_panel("Summary Statistics",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h6("Filters", style="font-weight:600; margin-bottom:14px;"),
                _small(ui.input_select("stat_municipality", "Municipality",
                                       choices=_munis, selected="All")),
                ui.hr(),
                ui.p("Select a municipality to overlay it on the trend chart.",
                     style=_NOTE),
                width=260,
            ),
            ui.tags.div(style="height:10px;"),

            ui.tags.div(ui.output_plot("hourly_profile", height="220px"),
                        style="max-width:680px;"),
            _cap("Strong morning peak (08–09h) and evening peak (16–17h) reflect "
                 "commuting and school schedules."),
            _sep(),

            ui.tags.div(ui.output_plot("weekday_heatmap", height="220px"),
                        style="max-width:680px;"),
            _cap("Weekdays show sharp commuter peaks; weekends show diffuse midday "
                 "activity. The boxed cell (Wed 12h) reflects a midday spike consistent "
                 "with Belgian schools running a half day on Wednesdays."),
            _sep(),

            ui.tags.div(ui.output_plot("trend_plot", height="240px"),
                        style="max-width:680px;"),
            _cap("Monthly mean count per active sensor: controls for network expansion "
                 "and reflects true traffic intensity. Seasonal peaks (summer) and troughs "
                 "(winter) are consistent year on year with a gradual upward trend."),
            ui.tags.div(style="height:20px;"),
        ),
    ),

    ui.nav_panel("Predictions",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h6("Filters", style="font-weight:600; margin-bottom:14px;"),
                _small(ui.input_select("pred_municipality", "Municipality",
                                       choices=_munis, selected="All")),
                ui.tags.div(style="margin-top:8px;"),
                ui.output_ui("pred_sidebar_extra"),
                ui.hr(),
                ui.output_ui("pred_date_note"),
                width=260,
            ),
            ui.tags.div(style="height:16px;"),
            ui.output_ui("pred_status"),
            ui.tags.div(style="height:8px;"),
            ui.output_plot("pred_plot", height="340px"),
            _cap("Daily mean counts. Close alignment between actual and predicted "
                 "lines indicates good model fit."),
            ui.tags.div(style="height:16px;"),
        ),
    ),

    title="Cycling Infrastructure Analytics",
)

def server(input, output, session):

    @reactive.Calc
    def stat_df():
        if DF is None:
            return pd.DataFrame()
        df = DF
        if input.stat_municipality() != "All":
            df = df[df["municipality"] == input.stat_municipality()]
        return df

    def _guard(df):
        if DF is None:  return _empty_plot("Data file not found.")
        if df.empty:    return _empty_plot("No data for the selected filters.")
        return None

    @render.plot
    def hourly_profile():
        err = _guard(stat_df())
        if err: return err
        profile = stat_df().groupby("hour")["count"].mean()
        fig, ax = plt.subplots(figsize=(7, 2.0))
        bars = ax.bar(profile.index, profile.values,
                      color=BLUE, alpha=0.75, width=0.7)
        for peak in [int(profile.loc[6:9].idxmax()), int(profile.loc[14:19].idxmax())]:
            bars[peak].set_alpha(1.0)
            bars[peak].set_edgecolor("#1a1a2e")
            bars[peak].set_linewidth(1.2)
            ax.annotate(f"{peak:02d}:00", xy=(peak, profile[peak]),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=7, color="#1a1a2e", fontweight="bold")
        ax.set(xlabel="Hour of day", ylabel="Mean count per hour",
               title="Mean cycling count by hour of day",
               xlim=(-0.6, 23.6), ylim=(0, profile.max() * 1.18))
        ax.set_xticks(range(0, 24, 2))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        fig.tight_layout(pad=1.5)
        return fig

    @render.plot
    def weekday_heatmap():
        err = _guard(stat_df())
        if err: return err
        pivot = (
            stat_df().groupby(["dayofweek", "hour"])["count"].mean()
              .unstack(fill_value=0)
              .reindex(index=range(7), columns=range(24), fill_value=0)
        )
        fig, ax = plt.subplots(figsize=(7, 2.2))
        ax.grid(False)
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(0, 24, 2)); ax.set_xticklabels(range(0, 24, 2))
        ax.set_yticks(range(7)); ax.set_yticklabels(DAY_NAMES)
        ax.set(xlabel="Hour of day", title="Mean count by day of week and hour of day")
        cbar = fig.colorbar(im, ax=ax, label="Mean count / hour", shrink=0.9, pad=0.015)
        cbar.ax.tick_params(labelsize=7)
        ax.add_patch(plt.Rectangle((11.5, 1.5), 1, 1,
                     fill=False, edgecolor="white", linewidth=2, zorder=5))
        ax.text(12, 2, "Wed 12h", ha="center", va="center",
                fontsize=6, color="white", fontweight="bold", zorder=6)
        fig.tight_layout(pad=1.5)
        return fig

    @render.plot
    def trend_plot():
        if DF is None: return _empty_plot("Data file not found.")
        flanders = _monthly_avg_per_sensor(DF)

        fig, ax = plt.subplots(figsize=(7, 2.3))
        ax.plot(flanders.index, flanders.values,
                color="#aaaaaa", linewidth=1.4, label="Flanders average")

        muni = input.stat_municipality()
        overlay = None
        if muni != "All":
            sub = DF[DF["municipality"] == muni]
            if not sub.empty:
                overlay = _monthly_avg_per_sensor(sub)
                ax.plot(overlay.index, overlay.values,
                        color=BLUE, linewidth=2.0, label=muni)

        vals = pd.concat([flanders, overlay]).dropna().values if overlay is not None else flanders.dropna().values
        if len(vals):
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            m = (hi - lo) * 0.12
            ax.set_ylim(max(0, lo - m), hi + m)

        ax.set(xlabel="Month", ylabel="Mean count / sensor / hour",
               title="Monthly mean count per active sensor (cyclists) — 2019–2026")
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        fig.autofmt_xdate(); fig.tight_layout(pad=1.5)
        return fig

    @render.ui
    def pred_sidebar_extra():
        widgets = [_small(ui.input_date_range("pred_date_range", "Date range",
                                               start="2025-05-01", end="2026-12-31",
                                               min="2025-05-01"))]
        if PRED_DF is not None:
            muni = input.pred_municipality()
            if muni != "All" and "municipality" in PRED_DF.columns:
                stations = PRED_DF[PRED_DF["municipality"] == muni]["site_name"].unique()
                widgets.insert(0, _small(ui.input_select(
                    "pred_station", "Station",
                    choices=["All stations"] + sorted(stations.tolist()),
                    selected="All stations",
                )))
        return ui.div(*widgets)

    @render.ui
    def pred_date_note():
        if PRED_DF is None: return ui.div()
        s = PRED_DF["timestamp_hour"].min().strftime("%Y-%m-%d")
        e = PRED_DF["timestamp_hour"].max().strftime("%Y-%m-%d")
        return ui.p(f"Test period: {s} to {e}. Model trained on earlier data.",
                    style=_NOTE)

    def _pred_filter(df):
        """Apply municipality/station/date filters to a predictions DataFrame."""
        if df is None or df.empty: return pd.DataFrame()
        muni = input.pred_municipality()
        if muni != "All" and "municipality" in df.columns:
            df = df[df["municipality"] == muni]
            station = _widget_value(input, "pred_station")
            if station and station != "All stations" and "site_name" in df.columns:
                df = df[df["site_name"] == station]
        dr = input.pred_date_range()
        if dr and len(dr) == 2:
            df = df[(df["timestamp_hour"] >= pd.to_datetime(dr[0])) &
                    (df["timestamp_hour"] <= pd.to_datetime(dr[1]))]
        return df

    @reactive.Calc
    def pred_df():
        """Filtered daily data — used for the plot."""
        if PRED_DAILY is None: return pd.DataFrame()
        return _pred_filter(PRED_DAILY)

    @render.ui
    def pred_status():
        if PRED_DF is None:
            return ui.div(
                ui.h5("Predictions not available"),
                ui.p("Run notebook 04_ModelBuilding.ipynb and save predictions to:"),
                ui.tags.code(str(PRED_PATH)),
                style=("background:#fff8e1; border-left:4px solid #f0a500;"
                       "padding:14px 18px; border-radius:4px; max-width:680px;"
                       "margin-bottom:16px;"),
            )
        df = pred_df()
        if df.empty:
            return ui.p("No predictions match the selected filters.", style="color:#666;")
        mae  = float(np.abs(df["actual"] - df["predicted"]).mean())
        rmse = float(np.sqrt(((df["actual"] - df["predicted"]) ** 2).mean()))
        def _m(label, val, is_int=False):
            fmt = f"{int(val):,}" if is_int else f"{val:.2f}"
            return ui.div(
                ui.tags.span(label, style="font-size:0.82em;color:#555;display:block;"),
                ui.tags.span(fmt,   style="font-size:1.35em;font-weight:600;"),
                style=("background:#f8f9fa;border-left:3px solid #2166ac;"
                       "padding:10px 16px;border-radius:4px;"),
            )
        return ui.div(ui.div(
            _m("MAE (mean absolute error)", mae),
            _m("RMSE (root mean squared error)", rmse),
            _m("Test observations", len(df), is_int=True),
            style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:8px;",
        ))

    @render.plot
    def pred_plot():
        if PRED_DF is None: return _empty_plot("")
        df = pred_df()
        if df.empty: return _empty_plot("No predictions for the selected filters.")
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(df["timestamp_hour"], df["actual"],    color=BLUE,      linewidth=1.4, label="Actual")
        ax.plot(df["timestamp_hour"], df["predicted"], color="#e6550d", linewidth=1.4,
                linestyle="--", label="Predicted", alpha=0.85)
        ax.set(xlabel="Date", ylabel="Mean count per hour",
               title="Daily mean count: actual vs predicted")
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        fig.autofmt_xdate(); fig.tight_layout(pad=1.5)
        return fig


def _empty_plot(message):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis("off")
    if message:
        ax.text(0.5, 0.5, message, ha="center", va="center",
                fontsize=10, color="#888", transform=ax.transAxes)
    return fig

def _widget_value(input_obj, name):
    try:    return getattr(input_obj, name)()
    except: return None

app = App(app_ui, server)