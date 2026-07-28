from utils.data_loader import load_price, load_lstm_model
from utils.predictor import backtest_and_metrics
import pandas as pd

STOCKS = ["BBCA", "BBRI", "BMRI"]
MODES = ["daily", "hourly"]
WINDOW_DAILY = 60
WINDOW_HOURLY = 12

print("=== LAPORAN EVALUASI MODEL ===\n")

for stock in STOCKS:
    for mode in MODES:
        print(f"Memproses {stock} ({mode})...")
        
        # Load Data
        ticker = stock + ".JK"
        period = "2y" if mode == "hourly" else "5y"
        interval = "1h" if mode == "hourly" else "1d"
        
        try:
            df = load_price(ticker, period=period, interval=interval)
        except Exception as e:
            print(f"[SKIP] Gagal download data {stock}: {e}")
            continue

        # Cek jika data kosong 
        if df.empty:
            print(f"[SKIP] Data kosong untuk {stock} (Mungkin timeout/internet).")
            continue

        close_vals = df["Close"].values.reshape(-1, 1)
        
        # Load Model
        try:
            model = load_lstm_model(stock, mode)
        except:
            print(f"[SKIP] Model tidak ditemukan untuk {stock} {mode}")
            continue
            
        # Evaluasi
        time_step = WINDOW_HOURLY if mode == "hourly" else WINDOW_DAILY
        metrics = backtest_and_metrics(model, close_vals, time_step)
        
        print(f"  -> RMSE : {metrics['rmse_decimal']:.5f}")
        print(f"  -> MAE  : {metrics['mae_decimal']:.5f}")
        print(f"  -> MAPE : {metrics['mape']:.2f} %\n")

print("=== SELESAI ===")