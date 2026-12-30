import os
import glob
import csv
import numpy as np

EXP_DIR = "/home/stack/devstack/experiments"
TEST_CMP_CSV = "/home/stack/devstack/test_predictions_compare.csv"
SUMMARY_TXT = "/home/stack/devstack/experiments_summary_report.txt"

def load_exp_csv(path):
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows

def summarize_run(rows):
    cur = np.array([float(r["current_mbps"]) for r in rows])
    pred = np.array([float(r["predicted_mbps"]) for r in rows])
    inf = np.array([float(r["inference_ms"]) for r in rows])
    cpu1 = np.array([float(r["vm1_cpu_pct"]) for r in rows])
    elapsed = np.array([float(r["elapsed_s"]) for r in rows])
    events = [r["event"] for r in rows]
    api_lats = [float(r["api_latency_s"]) for r in rows if float(r["api_latency_s"]) > 0]

    active = cur[cur > 10.0]
    mean_active = float(np.mean(active)) if len(active) > 0 else 0.0
    peak_mbps = float(np.max(cur))
    over_450_sec = float(np.sum(cur > 450.0) * 2.0)

    trig_idx = next((i for i, e in enumerate(events) if e == "QOS_APPLIED"), None)
    stab_idx = next((i for i, e in enumerate(events) if e.startswith("STABILIZED_")), None)

    settled_mean = 0.0
    if stab_idx is not None and stab_idx + 1 < len(cur):
        tail = cur[stab_idx:]
        tail_act = tail[tail > 10.0]
        settled_mean = float(np.mean(tail_act)) if len(tail_act) > 0 else float(np.mean(tail))
    elif trig_idx is None:
        settled_mean = mean_active

    api_lat = api_lats[0] if api_lats else 0.0
    e2e_lat = 0.0
    if stab_idx is not None:
        try:
            e2e_lat = float(events[stab_idx].split("_")[1].replace("s", ""))
        except Exception:
            e2e_lat = float(elapsed[stab_idx] - elapsed[trig_idx]) if trig_idx is not None else 0.0

    return {
        "peak_mbps": peak_mbps,
        "mean_active_mbps": mean_active,
        "over_450_sec": over_450_sec,
        "settled_mbps": settled_mean,
        "peak_vm1_cpu": float(np.max(cpu1)),
        "mean_inf_ms": float(np.mean(inf)),
        "api_lat_s": api_lat,
        "e2e_lat_s": e2e_lat,
        "t_trigger": float(elapsed[trig_idx]) if trig_idx is not None else None,
        "t_stabilized": float(elapsed[stab_idx]) if stab_idx is not None else None,
        "cur_at_trigger": float(cur[trig_idx]) if trig_idx is not None else None,
        "pred_at_trigger": float(pred[trig_idx]) if trig_idx is not None else None,
    }

def main():
    modes = ["no_qos", "static_qos", "aiops_lstm"]
    mode_labels = {
        "no_qos": "1. Khong QoS (Mac dinh)",
        "static_qos": "2. QoS co dinh 100 Mbps",
        "aiops_lstm": "3. LSTM + QoS tu dong"
    }

    lines = []
    lines.append("================================================================================")
    lines.append("BAO CAO THONG KE THUC NGHIEM DOI CHUNG 3 KICH BAN (CHAY LAP LAI)")
    lines.append("================================================================================")

    all_stats = {}
    sample_runs = {}

    for m in modes:
        files = sorted(glob.glob(os.path.join(EXP_DIR, f"exp_{m}_run*.csv")))
        if not files:
            print(f"[CANH BAO] Chua co file du lieu cho che do {m}")
            continue
        run_metrics = []
        for fp in files:
            rows = load_exp_csv(fp)
            if not rows:
                continue
            if m not in sample_runs:
                sample_runs[m] = rows
            run_metrics.append(summarize_run(rows))
        all_stats[m] = run_metrics

    lines.append(f"{'Kich ban':<25} | {'So lan':>6} | {'Dinh (Mbps)':>14} | {'TB Co tai':>14} | {'TG >450M (s)':>13} | {'Sau QoS (Mbps)':>14}")
    lines.append("-" * 98)

    for m in modes:
        if m not in all_stats or not all_stats[m]:
            continue
        ms = all_stats[m]
        n = len(ms)
        pk = [x["peak_mbps"] for x in ms]
        mn = [x["mean_active_mbps"] for x in ms]
        ov = [x["over_450_sec"] for x in ms]
        st = [x["settled_mbps"] for x in ms]
        lines.append(
            f"{mode_labels[m]:<25} | {n:6d} | "
            f"{np.mean(pk):6.1f}+/-{np.std(pk):4.1f} | "
            f"{np.mean(mn):6.1f}+/-{np.std(mn):4.1f} | "
            f"{np.mean(ov):6.1f}+/-{np.std(ov):4.1f} | "
            f"{np.mean(st):6.1f}+/-{np.std(st):4.1f}"
        )

    if "aiops_lstm" in all_stats and all_stats["aiops_lstm"]:
        ms = all_stats["aiops_lstm"]
        lines.append("")
        lines.append("--- CHI TIET TIMELINE & DO TRE KICH BAN LSTM + QOS TU DONG ---")
        for idx, x in enumerate(ms, 1):
            lines.append(
                f"Lan #{idx}: Trigger tai t={x['t_trigger']}s (Cur={x['cur_at_trigger']} Mbps -> AI={x['pred_at_trigger']} Mbps) | "
                f"API={x['api_lat_s']:.2f}s | End-to-End={x['e2e_lat_s']:.2f}s | Dinh={x['peak_mbps']:.2f} Mbps"
            )
        apis = [x["api_lat_s"] for x in ms if x["api_lat_s"] > 0]
        e2es = [x["e2e_lat_s"] for x in ms if x["e2e_lat_s"] > 0]
        infs = [x["mean_inf_ms"] for x in ms]
        lines.append(
            f"Trung binh: Inference = {np.mean(infs):.2f} ms | "
            f"Neutron API = {np.mean(apis):.2f}s | End-to-End = {np.mean(e2es):.2f}s"
        )

    lines.append("================================================================================")
    report = "\n".join(lines)
    print("\n" + report)
    with open(SUMMARY_TXT, "w") as f:
        f.write(report + "\n")
    print(f"\nDa luu bao cao thong ke tai: {SUMMARY_TXT}")

    # Ve 3 bieu do PNG do phan giai cao (300 DPI) neu co matplotlib
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Hinh 1: Doi chieu 3 kich ban
        if len(sample_runs) >= 2:
            plt.figure(figsize=(10, 4.8))
            colors = {"no_qos": "#d62728", "static_qos": "#ff7f0e", "aiops_lstm": "#1f77b4"}
            names = {
                "no_qos": "Khong QoS (Qua tai keo dai)",
                "static_qos": "QoS co dinh 100 Mbps (Lang phi vung thap)",
                "aiops_lstm": "LSTM du bao + QoS tu dong (Toi uu)"
            }
            for m in modes:
                if m in sample_runs:
                    t = [float(r["elapsed_s"]) for r in sample_runs[m]]
                    y = [float(r["current_mbps"]) for r in sample_runs[m]]
                    plt.plot(t, y, label=names[m], color=colors[m], linewidth=2.0)
            plt.axhline(450, color="gray", linestyle="--", linewidth=1.2, label="Nguong canh bao 450 Mbps")
            plt.axhline(100, color="green", linestyle=":", linewidth=1.2, label="Gioi han QoS 100 Mbps")
            plt.title("Doi chieu thong luong mang giua 3 kich ban thuc nghiem")
            plt.xlabel("Thoi gian (giay)")
            plt.ylabel("Thong luong mang (Mbps)")
            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            fig1 = os.path.join(EXP_DIR, "fig_3scenarios_comparison.png")
            plt.savefig(fig1, dpi=300)
            plt.close()
            print(f"Da xuat bieu do: {fig1}")

        # Hinh 2: Timeline chi tiet kich ban AIOPS LSTM
        if "aiops_lstm" in sample_runs:
            rows = sample_runs["aiops_lstm"]
            t = [float(r["elapsed_s"]) for r in rows]
            cur = [float(r["current_mbps"]) for r in rows]
            pred = [float(r["predicted_mbps"]) for r in rows]
            events = [r["event"] for r in rows]

            plt.figure(figsize=(10, 4.8))
            plt.plot(t, cur, label="Luu luong thuc te (Current Mbps)", color="#1f77b4", linewidth=2.0)
            plt.plot(t, pred, label="Du bao LSTM (+6s)", color="#9467bd", linestyle="--", linewidth=1.8)
            plt.axhline(450, color="red", linestyle=":", linewidth=1.2, label="Nguong 450 Mbps")

            trig_i = next((i for i, e in enumerate(events) if e == "QOS_APPLIED"), None)
            stab_i = next((i for i, e in enumerate(events) if e.startswith("STABILIZED_")), None)
            if trig_i is not None:
                plt.axvline(t[trig_i], color="#d62728", linestyle="-.", linewidth=1.4)
                plt.annotate(
                    f"AI Trigger (t={t[trig_i]:.0f}s)\nAPI={rows[trig_i]['api_latency_s']}s",
                    xy=(t[trig_i], pred[trig_i]),
                    xytext=(t[trig_i] + 4, min(630, pred[trig_i] + 40)),
                    arrowprops=dict(arrowstyle="->", color="#d62728"),
                    fontsize=9, fontweight="bold", color="#d62728"
                )
            if stab_i is not None:
                plt.axvline(t[stab_i], color="#2ca02c", linestyle="-.", linewidth=1.4)
                plt.annotate(
                    f"On dinh (t={t[stab_i]:.0f}s)\n{events[stab_i]}",
                    xy=(t[stab_i], cur[stab_i]),
                    xytext=(t[stab_i] + 4, cur[stab_i] + 70),
                    arrowprops=dict(arrowstyle="->", color="#2ca02c"),
                    fontsize=9, fontweight="bold", color="#2ca02c"
                )

            plt.title("Timeline du bao som (+6s), kich hoat Neutron API va on dinh luu luong")
            plt.xlabel("Thoi gian (giay)")
            plt.ylabel("Thong luong mang (Mbps)")
            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            fig2 = os.path.join(EXP_DIR, "fig_aiops_timeline.png")
            plt.savefig(fig2, dpi=300)
            plt.close()
            print(f"Da xuat bieu do: {fig2}")

        # Hinh 3: Doi chieu Thuc te vs LSTM vs Persistence vs MA-8
        if os.path.exists(TEST_CMP_CSV):
            with open(TEST_CMP_CSV, "r") as f:
                t_rows = [r for r in csv.DictReader(f) if r["run_name"] == "test_01_ramp_unseen"]
            if t_rows:
                idx = np.arange(len(t_rows)) * 2.0
                act = [float(r["actual_plus6s_mbps"]) for r in t_rows]
                lstm = [float(r["lstm_pred_mbps"]) for r in t_rows]
                pers = [float(r["persistence_pred_mbps"]) for r in t_rows]
                ma8 = [float(r["ma8_pred_mbps"]) for r in t_rows]

                plt.figure(figsize=(10, 4.8))
                plt.plot(idx, act, label="Thuc te sau +6s (Ground Truth)", color="black", linewidth=2.2)
                plt.plot(idx, lstm, label="LSTM (+6s)", color="#1f77b4", linewidth=1.9)
                plt.plot(idx, pers, label="Persistence (Baseline)", color="#ff7f0e", linestyle="--", linewidth=1.5)
                plt.plot(idx, ma8, label="Moving Average MA-8", color="#2ca02c", linestyle=":", linewidth=1.5)
                plt.title("Doi chieu du bao +6s tren kich ban leo doc doc lap (test_01_ramp_unseen)")
                plt.xlabel("Thoi gian (giay)")
                plt.ylabel("Thong luong mang (Mbps)")
                plt.legend(loc="upper left")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                fig3 = os.path.join(EXP_DIR, "fig_model_comparison.png")
                plt.savefig(fig3, dpi=300)
                plt.close()
                print(f"Da xuat bieu do: {fig3}")

    except ImportError:
        print("[GHI CHU] Chua cai matplotlib (chay 'pip install matplotlib' neu muon tu dong xuat 3 file anh PNG).")

if __name__ == "__main__":
    main()
