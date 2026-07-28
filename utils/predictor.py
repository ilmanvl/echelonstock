import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from math import sqrt

def create_dataset(dataset, time_step=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - time_step - 1):
        a = dataset[i:(i + time_step), 0]
        dataX.append(a)
        dataY.append(dataset[i + time_step, 0])
    return np.array(dataX), np.array(dataY)

def backtest_and_metrics(model, close_values, time_step):
    """
    Simulasi prediksi (Backtesting) untuk menghitung RMSE/MAPE di Website.
    """
    # Scaling Data
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(close_values.reshape(-1, 1))
    
    # Split Data (80% Training)
    training_size = int(len(data_scaled) * 0.80)
    train_data = data_scaled[0:training_size, :]
    test_data = data_scaled[training_size:len(data_scaled), :]

    # Create Dataset 
    X_train, y_train = create_dataset(train_data, time_step)
    X_test, y_test = create_dataset(test_data, time_step)

    # Reshape ke 3D [samples, time_steps, features]
    if len(X_train) == 0 or len(X_test) == 0:
        return {
            "scaler": scaler, "rmse": 0, "mape": 0, "mae": 0,
            "train_pred": [], "test_pred": []
        }

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    # Prediksi
    train_pred = model.predict(X_train, verbose=0)
    test_pred = model.predict(X_test, verbose=0)

    # Inverse Transform (Kembalikan ke Rupiah)
    train_pred_rp = scaler.inverse_transform(train_pred)
    test_pred_rp = scaler.inverse_transform(test_pred)
    
    # Ambil Y asli (Target) untuk hitung error
    y_test_rp = scaler.inverse_transform(y_test.reshape(-1, 1))

    # Hitung Akurasi
    rmse = sqrt(mean_squared_error(y_test_rp, test_pred_rp))
    mae = mean_absolute_error(y_test_rp, test_pred_rp)
    mape = mean_absolute_percentage_error(y_test_rp, test_pred_rp) * 100

    return {
        "scaler": scaler,
        "rmse": rmse,
        "mape": mape,
        "mae": mae,
        "train_pred": train_pred_rp.flatten(),
        "test_pred": test_pred_rp.flatten(),
        "train_len": len(train_pred_rp),
        "test_len": len(test_pred_rp),
        "training_size": training_size 
    }

def recursive_forecast(model, last_window_scaled, steps):
    """
    Fitur 7 Hari: Menggunakan hasil prediksi hari ini untuk input besok.
    """
    preds = []
    curr_window = last_window_scaled.copy()
    
    for _ in range(steps):
        # Reshape input [1, time_step, 1]
        input_reshaped = curr_window.reshape(1, len(curr_window), 1)
        
        # Prediksi 1 langkah
        pred_val = model.predict(input_reshaped, verbose=0)[0, 0]
        preds.append(pred_val)
        
        # Update window: Hapus data terlama, masukkan prediksi baru
        curr_window = np.append(curr_window[1:], pred_val)
        
    return np.array(preds)