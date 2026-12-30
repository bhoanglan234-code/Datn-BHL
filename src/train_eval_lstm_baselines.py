import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import glob
import csv
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# 1. CAU HINH DONG BO VOI HE THONG AIOPS
DATA_DIR = "/home/stack/devstack/datasets"
MODEL_OUT = "/home/stack/devstack/lstm_proactive_v2.keras"
REPORT_OUT = "/home/stack/devstack/model_comparison_report.txt"
PRED_CSV_OUT = "/home/stack/devstack/test_predictions_compare.csv"

WINDOW_SIZE = 8          # 8 mau lich su (16 giay)
HORIZON = 3              # Du bao som 3 buoc (+6 giay)
MAX_SCALE_MBPS = 700.0   # Thang chuan hoa co dinh [0, 700] Mbps
THRESHOLD_MBPS = 450.0   # Nguong canh bao nghen som
EPOCHS = 80
BATCH_SIZE = 16
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# 2. DOC CHUOI RECV_MBPS TU TUNG FILE CSV DOC LAP
def load_series_from_csv(path):
    vals = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                vals.append(float(row["recv_mbps"]))
            except Exception:
                continue
    return np.array(vals, dtype=np.float32)

# Cat cua so truot rieng trong tung lan chay (khong noi chong gay nhieu)
def build_windows_for_files(file_list):
    X_list, y_list, meta_list = [], [], []
    for path in file_list:
        run_name = os.path.splitext(os.path.basename(path))[0]
        series = load_series_from_csv(path)
        n = len(series)
        max_start = n - WINDOW_SIZE - HORIZON + 1
        if max_start <= 0:
            print(f"[BO QUA] {run_name} qua ngan ({n} mau).")
            continue
        scaled = np.clip(series / MAX_SCALE_MBPS, 0.0, 1.0)
        for i in range(max_start):
            X_list.append(scaled[i : i + WINDOW_SIZE])
            y_list.append(scaled[i + WINDOW_SIZE + HORIZON - 1])
            meta_list.append((run_name, i + WINDOW_SIZE - 1, float(series[i + WINDOW_SIZE - 1])))
    if not X_list:
        return np.empty((0, WINDOW_SIZE, 1), dtype=np.float32), np.empty((0,), dtype=np.float32), []
    X = np.array(X_list, dtype=np.float32).reshape(-1, WINDOW_SIZE, 1)
    y = np.array(y_list, dtype=np.float32)
    return X, y, meta_list

# 3. HAM TINH CHI SO DANH GIA (THUAN NUMPY)
def evaluate_predictions(y_true_mbps, y_pred_mbps, threshold=THRESHOLD_MBPS):
    err = y_pred_mbps - y_true_mbps
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true_mbps - np.mean(y_true_mbps)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 0.0

    # Danh gia kha nang canh bao su kien vuot nguong >= 450 Mbps
    true_pos_evt = y_true_mbps >= threshold
    pred_pos_evt = y_pred_mbps >= threshold
    tp = int(np.sum(true_pos_evt & pred_pos_evt))
    fp = int(np.sum((~true_pos_evt) & pred_pos_evt))
    fn = int(np.sum(true_pos_evt & (~pred_pos_evt)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "MAE": mae, "RMSE": rmse, "R2": r2,
        "Precision": precision, "Recall": recall, "F1": f1,
        "TP": tp, "FP": fp, "FN": fn
    }

def main():
    all_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if not all_files:
        print(f"[LOI] Khong tim thay file CSV nao trong {DATA_DIR}!")
        return

    train_files = [p for p in all_files if os.path.basename(p).startswith("train_")]
    val_files = [p for p in all_files if os.path.basename(p).startswith("val_")]
    test_files = [p for p in all_files if os.path.basename(p).startswith("test_")]

    # Tu dong chia theo thu tu file neu khong dat tien to train_/val_/test_
    if not train_files or not val_files or not test_files:
        print("[THONG BAO] Khong du 3 nhom tien to train_/val_/test_, tu dong chia theo thu tu file...")
        n_f = len(all_files)
        if n_f < 3:
            print("[LOI] Can it nhat 3 file chay doc lap de chia Train / Validation / Test!")
            return
        n_test = max(1, int(round(n_f * 0.2)))
        n_val = max(1, int(round(n_f * 0.2)))
        train_files = all_files[: n_f - n_val - n_test]
        val_files = all_files[n_f - n_val - n_test : n_f - n_test]
        test_files = all_files[n_f - n_test :]

    X_train, y_train, _ = build_windows_for_files(train_files)
    X_val, y_val, _ = build_windows_for_files(val_files)
    X_test, y_test, test_meta = build_windows_for_files(test_files)

    print(f"So file Train: {len(train_files)} ({len(X_train)} cua so)")
    print(f"So file Val  : {len(val_files)} ({len(X_val)} cua so)")
    print(f"So file Test : {len(test_files)} ({len(X_test)} cua so)\n")

    # 4. XAY DUNG VA HUAN LUYEN MO HINH LSTM
    model = Sequential([
        Input(shape=(WINDOW_SIZE, 1)),
        LSTM(32, return_sequences=False),
        Dropout(0.1),
        Dense(16, activation="relu"),
        Dense(1, activation="linear")
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.002), loss="mse", metrics=["mae"])

    early_stop = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
    )

    print("Dang huan luyen mo hinh LSTM (+6s)...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=[early_stop],
        verbose=1
    )

    model.save(MODEL_OUT)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    # 5. DU BAO TREN TAP TEST DOC LAP VA DOI CHIEU 2 MO HINH NEN
    y_true_mbps = y_test * MAX_SCALE_MBPS
    lstm_pred_mbps = np.clip(model.predict(X_test, verbose=0).flatten(), 0.0, 1.2) * MAX_SCALE_MBPS

    # Baseline 1: Persistence (du bao t+6s bang chinh gia tri hien tai y_t)
    persist_pred_mbps = X_test[:, -1, 0] * MAX_SCALE_MBPS

    # Baseline 2: Moving Average (trung binh truot 8 mau gan nhat)
    ma_pred_mbps = np.mean(X_test[:, :, 0], axis=1) * MAX_SCALE_MBPS

    res_lstm = evaluate_predictions(y_true_mbps, lstm_pred_mbps)
    res_persist = evaluate_predictions(y_true_mbps, persist_pred_mbps)
    res_ma = evaluate_predictions(y_true_mbps, ma_pred_mbps)

    # Danh gia them tren rieng vung bien thien (current > 10 Mbps hoac actual > 10 Mbps)
    active_mask = (persist_pred_mbps > 10.0) | (y_true_mbps > 10.0)
    res_lstm_act = evaluate_predictions(y_true_mbps[active_mask], lstm_pred_mbps[active_mask])
    res_persist_act = evaluate_predictions(y_true_mbps[active_mask], persist_pred_mbps[active_mask])
    res_ma_act = evaluate_predictions(y_true_mbps[active_mask], ma_pred_mbps[active_mask])

    # 6. XUAT FILE CSV DE VE BIEU DO BAO CAO
    with open(PRED_CSV_OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "run_name", "step_idx", "current_mbps",
            "actual_plus6s_mbps", "lstm_pred_mbps",
            "persistence_pred_mbps", "ma8_pred_mbps"
        ])
        for idx, meta in enumerate(test_meta):
            writer.writerow([
                meta[0], meta[1], f"{meta[2]:.2f}",
                f"{y_true_mbps[idx]:.2f}", f"{lstm_pred_mbps[idx]:.2f}",
                f"{persist_pred_mbps[idx]:.2f}", f"{ma_pred_mbps[idx]:.2f}"
            ])

    # 7. IN VA LUU BAO CAO SO SANH
    lines = []
    lines.append("========================================================================")
    lines.append("BAO CAO DANH GIA MO HINH LSTM (+6s) VS. BASELINE TREN TAP TEST DOC LAP")
    lines.append("========================================================================")
    lines.append(f"Train files ({len(train_files)}): {[os.path.basename(p) for p in train_files]}")
    lines.append(f"Val files   ({len(val_files)}): {[os.path.basename(p) for p in val_files]}")
    lines.append(f"Test files  ({len(test_files)}): {[os.path.basename(p) for p in test_files]}")
    lines.append(f"So cua so   : Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
    lines.append(f"Cau hinh    : Window={WINDOW_SIZE} (16s) | Horizon={HORIZON} (+6s) | Best Epoch={best_epoch}")
    lines.append(f"Model saved : {MODEL_OUT} ({model.count_params():,} params)")
    lines.append("")
    lines.append("--- 1. KET QUA TREN TOAN BO TAP TEST ---")
    lines.append(f"{'Mo hinh':<20} | {'MAE (Mbps)':>10} | {'RMSE (Mbps)':>11} | {'R2':>8} | {'Prec':>6} | {'Rec':>6} | {'F1':>6}")
    lines.append("-" * 78)
    for name, r in [("LSTM (+6s)", res_lstm), ("Persistence", res_persist), ("Moving Avg (MA-8)", res_ma)]:
        lines.append(
            f"{name:<20} | {r['MAE']:10.2f} | {r['RMSE']:11.2f} | {r['R2']:8.4f} | "
            f"{r['Precision']:6.3f} | {r['Recall']:6.3f} | {r['F1']:6.3f}"
        )

    lines.append("")
    lines.append("--- 2. KET QUA RIENG TREN GIAI DOAN CO TAI (>10 Mbps) ---")
    lines.append(f"{'Mo hinh':<20} | {'MAE (Mbps)':>10} | {'RMSE (Mbps)':>11} | {'R2':>8} | {'Prec':>6} | {'Rec':>6} | {'F1':>6}")
    lines.append("-" * 78)
    for name, r in [("LSTM (+6s)", res_lstm_act), ("Persistence", res_persist_act), ("Moving Avg (MA-8)", res_ma_act)]:
        lines.append(
            f"{name:<20} | {r['MAE']:10.2f} | {r['RMSE']:11.2f} | {r['R2']:8.4f} | "
            f"{r['Precision']:6.3f} | {r['Recall']:6.3f} | {r['F1']:6.3f}"
        )
    lines.append("========================================================================")

    report_text = "\n".join(lines)
    print("\n" + report_text)
    with open(REPORT_OUT, "w") as f:
        f.write(report_text + "\n")
    print(f"\nDa luu bao cao tai: {REPORT_OUT}")
    print(f"Da luu du lieu ve bieu do tai: {PRED_CSV_OUT}")

if __name__ == "__main__":
    main()
