from flask import Flask, render_template, request
from markupsafe import Markup
from utils.data_loader import load_price, load_lstm_model, get_news
from utils.predictor import backtest_and_metrics, recursive_forecast
import pandas as pd
import numpy as np
from bokeh.embed import components
from bokeh.models import HoverTool, DatetimeTickFormatter, NumeralTickFormatter, ColumnDataSource
from bokeh.plotting import figure
from datetime import timedelta
from sklearn.metrics import mean_absolute_error

app = Flask(__name__)

WINDOW_DAILY = 60
WINDOW_HOURLY = 12
STOCKS = ["BBCA", "BBRI", "BMRI"]

# Peraturan market BEI
MARKET_OPEN = 9     # jam buka pasar (09:00)
MARKET_CLOSE = 16   # jam tutup pasar (16:00)

def next_market_hours(start_timestamp, steps):
    dates = []
    cur = start_timestamp

    while len(dates) < steps:
        # Aturan Jam Buka
        if cur.hour < 9: 
            cur = cur.replace(hour=9, minute=0)

        if cur.hour == 12:
            cur = cur.replace(hour=13, minute=0)

        if cur.hour > 16:
            cur = (cur + timedelta(days=1)).replace(hour=9, minute=0)

        # Aturan Weekend
        while cur.weekday() >= 5:
            cur = (cur + timedelta(days=1)).replace(hour=9, minute=0)

        dates.append(cur)
        cur += timedelta(hours=1)

    return pd.to_datetime(dates)


#   FUNGSI PEMBUAT GRAFIK BOKEH (PREDIKSI)
def make_stock_plot(plot_df, future_df, stock, mode):
    plot_full = pd.concat([plot_df, future_df], ignore_index=True)
    plot_full = plot_full.where(pd.notnull(plot_full), None)

    source = ColumnDataSource(plot_full)

    p = figure(
        x_axis_type="datetime",
        height=480,
        sizing_mode="stretch_width",
        title=f"{stock} — Harga & Prediksi ({'Per Jam' if mode=='hourly' else 'Harian'})"
    )

    p.line("Date", "Harga Asli", source=source, legend_label="Harga Asli", line_width=2, color="#1f77b4")
    p.line("Date", "Prediksi Latih", source=source, legend_label="Prediksi Latih", line_width=1, color="orange")
    p.line("Date", "Prediksi Uji", source=source, legend_label="Prediksi Uji & Forecast", line_width=2, color="red")

    p.yaxis.formatter = NumeralTickFormatter(format="Rp 0,0")
    p.xaxis.formatter = DatetimeTickFormatter(days="%d %b %Y", months="%b %Y", hours="%H:%M")

    hover = HoverTool(
        tooltips=[
            ("Tanggal", "@Date{%F %H:%M}"),
            ("Harga", "Rp @{Harga Asli}{0,0}"),
            ("Pred Latih", "Rp @{Prediksi Latih}{0,0}"),
            ("Pred Uji", "Rp @{Prediksi Uji}{0,0}"),
        ],
        formatters={"@Date": "datetime"},
        mode="vline"
    )
    p.add_tools(hover)
    p.legend.location = "top_left"
    p.legend.click_policy = "hide"

    script, div = components(p)
    return script, div


#   ROUTE HOME
@app.route("/")
def home():
    description = (
        "Sistem ini mengimplementasikan model Long Short-Term Memory (LSTM) untuk memprediksi "
        "harga saham sektor perbankan (BBCA/BBRI/BMRI)."
    )
    
    news = get_news("^JKSE")
    return render_template("home.html", description=description, news=news)


#   ROUTE PREDICT
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":

        # Input user
        stock = request.form.get("stock")
        horizon = request.form.get("horizon")

        mode = "daily"
        steps = 1

        if horizon == "1jam":
            mode = "hourly"
            steps = 7
        elif horizon == "7":
            steps = 7
        else:
            steps = int(horizon)

        ticker = stock + ".JK"

        # Load data harga
        period = "2y" if mode == "hourly" else "5y"
        interval = "1h" if mode == "hourly" else "1d"
        time_step = WINDOW_HOURLY if mode == "hourly" else WINDOW_DAILY

        df = load_price(ticker, period=period, interval=interval)

        # Konversi timezone
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert("Asia/Jakarta")
        else:
            df.index = df.index.tz_convert("Asia/Jakarta")

        df.index = df.index.tz_localize(None)

        if mode == "hourly":
            df = df.between_time(f"{MARKET_OPEN:02d}:00", f"{MARKET_CLOSE:02d}:00")
            df = df[df.index.minute == 0]

        if df.empty:
            return render_template("predict.html", stocks=STOCKS, error="Gagal mengambil data harga.")

        # Data untuk model
        close_vals = df["Close"].values.reshape(-1, 1)
        training_size = int(len(close_vals) * 0.80)

        # Load model LSTM
        model = load_lstm_model(stock, mode)

        # Backtest dan metrik
        metrics = backtest_and_metrics(model, close_vals, time_step)

        scaler = metrics["scaler"]
        scaled_all = scaler.transform(close_vals)
        last_window_scaled = scaled_all[-time_step:].reshape(-1)

        # Prediksi future 
        scaled_preds = recursive_forecast(model, last_window_scaled, steps)
        preds_rp = scaler.inverse_transform(scaled_preds.reshape(-1, 1)).flatten()

        # Buat future dates
        last_date = df.index.max()

        if mode == "hourly":
            next_start_date = last_date + timedelta(hours=1)
            if next_start_date.hour < MARKET_OPEN:
                next_start_date = next_start_date.replace(hour=MARKET_OPEN, minute=0, second=0, microsecond=0)
            if next_start_date.hour > MARKET_CLOSE:
                next_start_date = (next_start_date + timedelta(days=1)).replace(hour=MARKET_OPEN, minute=0, second=0, microsecond=0)
            while next_start_date.weekday() >= 5:
                next_start_date = (next_start_date + timedelta(days=1)).replace(hour=MARKET_OPEN, minute=0, second=0, microsecond=0)
            future_dates = next_market_hours(next_start_date, steps)
        else:
            next_start_date = last_date + timedelta(days=1)
            while next_start_date.weekday() >= 5:
                next_start_date += timedelta(days=1)
            future_dates = pd.bdate_range(start=next_start_date, periods=steps)

        #   Membangun plot_df
        N = len(df)
        plot_df = pd.DataFrame(index=df.index)
        plot_df["Harga Asli"] = df["Close"]

        # Latih
        train_series = np.full((N,), np.nan)
        train_start = time_step
        train_end = train_start + len(metrics["train_pred"])
        train_series[train_start:train_end] = metrics["train_pred"].flatten()
        plot_df["Prediksi Latih"] = train_series

        # Uji
        test_series = np.full((N,), np.nan)
        test_start = training_size + time_step
        test_end = test_start + len(metrics["test_pred"])
        if test_end > N:
            test_end = N
        test_series[test_start:test_end] = metrics["test_pred"][:test_end-test_start].flatten()
        plot_df["Prediksi Uji"] = test_series

        plot_df = plot_df.reset_index()
        plot_df.columns.values[0] = "Date"
        plot_df["Date"] = pd.to_datetime(plot_df["Date"]).dt.tz_localize(None)

        future_df = pd.DataFrame({
            "Date": future_dates,
            "Prediksi Uji": preds_rp
        })

        # Generate grafik Bokeh
        script, div = make_stock_plot(plot_df, future_df, stock, mode)

        # News
        news = get_news(ticker)

        # Metrics
        rmse_val = metrics.get("rmse", None)
        mape_val = metrics.get("mape", None)
        mae_val = metrics.get("mae", None)
        
        display_metrics = {
            "RMSE": f"Rp {rmse_val:.2f}" if rmse_val is not None else "N/A",
            "MAPE": f"{mape_val:.2f} %" if mape_val is not None else "N/A",
            "MAE": (f"Rp {mae_val:.2f}" if mae_val is not None else "N/A")
        }

        raw_df = df.tail(5).copy()
        raw_close = raw_df["Close"]
        if isinstance(raw_close, pd.DataFrame):
            if raw_close.shape[1] == 1:
                raw_close_series = raw_close.iloc[:, 0]
            else:
                raw_close_series = raw_close.squeeze()
                if not isinstance(raw_close_series, pd.Series):
                    raw_close_series = raw_close.iloc[:, 0]
        else:
            raw_close_series = raw_close
        
        raw_close_series = pd.to_numeric(raw_close_series, errors="coerce").dropna()
        date_format = "%Y-%m-%d %H:%M" if mode == "hourly" else "%Y-%m-%d"
        raw_data = list(zip(raw_df.index.strftime(date_format), raw_close_series.values))
        
        fmt_pred = "%Y-%m-%d %H:%M" if mode == "hourly" else "%Y-%m-%d"

        return render_template(
            "result.html",
            stock=stock,
            horizon=horizon,
            steps=steps,
            script=Markup(script),
            div=Markup(div),
            predictions=list(zip(pd.to_datetime(future_dates).strftime(fmt_pred), preds_rp.round(2))),
            news=news,
            metrics=display_metrics,
            raw_data=raw_data
        )

    news = get_news("^JKSE")
    return render_template("predict.html", stocks=STOCKS, news=news)


if __name__ == "__main__":
    app.run(debug=True, port=5001)