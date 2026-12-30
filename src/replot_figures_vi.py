import os
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def parse_args():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parser = argparse.ArgumentParser(description="Ve lai tron bo 7 bieu do Tieng Viet 300 DPI cho Chuong 4")
    parser.add_argument("--results-dir", type=str, default=os.path.join(repo_root, "results"),
                        help="Thu muc chua exp_*.csv va test_predictions_compare.csv")
    parser.add_argument("--out-dir", type=str, default=os.path.join(repo_root, "results", "figures"),
                        help="Thu muc xuat cac tep anh 300 DPI")
    return parser.parse_args()

def main():
    args = parse_args()
    exp_dir = args.results_dir
    out_dir = args.out_dir
    test_cmp_csv = os.path.join(exp_dir, "test_predictions_compare.csv")
    os.makedirs(out_dir, exist_ok=True)

    # 1. HINH 1: Doi chieu 3 kich ban (khong de chu thich)
    modes = ["no_qos", "static_qos", "aiops_lstm"]
    runs = {}
    for m in modes:
        fp = os.path.join(exp_dir, f"exp_{m}_run1.csv")
        if os.path.exists(fp):
            runs[m] = load_csv(fp)

    if len(runs) >= 2:
        fig, ax = plt.subplots(figsize=(10.5, 5.0))
        styles = {
            "no_qos": ("Không QoS (Quá tải kéo dài)", "#d62728", "-"),
            "static_qos": ("QoS cố định 100 Mbps (Lãng phí vùng thấp)", "#ff7f0e", "-"),
            "aiops_lstm": ("LSTM dự báo + QoS tự động (Đề xuất)", "#1f77b4", "-"),
        }
        max_y = 500.0
        for m in modes:
            if m in runs:
                t = [float(r["elapsed_s"]) for r in runs[m]]
                y = [float(r["current_mbps"]) for r in runs[m]]
                max_y = max(max_y, max(y))
                lbl, col, ls = styles[m]
                ax.plot(t, y, label=lbl, color=col, linestyle=ls, linewidth=2.1)

        ax.axhline(450, color="#555555", linestyle="--", linewidth=1.3, label="Ngưỡng cảnh báo 450 Mbps")
        ax.axhline(100, color="#2ca02c", linestyle=":", linewidth=1.4, label="Giới hạn QoS 100 Mbps")

        ax.set_title("Đối chiếu thông lượng mạng giữa 3 kịch bản thực nghiệm", fontsize=12.5, fontweight="bold", pad=12)
        ax.set_xlabel("Thời gian (giây)", fontsize=11)
        ax.set_ylabel("Thông lượng mạng (Mbps)", fontsize=11)
        ax.set_ylim(-15, max_y * 1.15)
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9.5)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out1 = os.path.join(out_dir, "fig1_3scenarios_comparison_vi.png")
        plt.savefig(out1, dpi=300)
        plt.close()
        print("Da xuat:", out1)

    # 2. HINH 2: Timeline chi tiet cho ca 3 lan chay aiops_lstm
    for rid in [1, 2, 3]:
        fp = os.path.join(exp_dir, f"exp_aiops_lstm_run{rid}.csv")
        if not os.path.exists(fp):
            continue
        rows = load_csv(fp)
        t = [float(r["elapsed_s"]) for r in rows]
        cur = [float(r["current_mbps"]) for r in rows]
        pred = [float(r["predicted_mbps"]) for r in rows]
        events = [r["event"] for r in rows]

        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        ax.plot(t, cur, label="Lưu lượng thực tế (Mbps)", color="#1f77b4", linewidth=2.2)
        ax.plot(t, pred, label="Dự báo LSTM (+6s)", color="#9467bd", linestyle="--", linewidth=1.8)
        ax.axhline(450, color="#d62728", linestyle=":", linewidth=1.3, label="Ngưỡng cảnh báo 450 Mbps")

        trig_i = next((i for i, e in enumerate(events) if e == "QOS_APPLIED"), None)
        stab_i = next((i for i, e in enumerate(events) if e.startswith("STABILIZED_")), None)

        top_y = max(max(cur), max(pred), 480) + 95
        ax.set_ylim(-20, top_y)

        if trig_i is not None:
            api_s = float(rows[trig_i]["api_latency_s"])
            ax.axvline(t[trig_i], color="#d62728", linestyle="-.", linewidth=1.4)
            ax.scatter([t[trig_i]], [pred[trig_i]], color="#d62728", s=45, zorder=5)
            ax.annotate(
                f"AI kích hoạt (t = {t[trig_i]:.0f}s)\nThực tế: {cur[trig_i]:.1f} → Dự báo: {pred[trig_i]:.1f} Mbps\nNeutron API: {api_s:.2f}s",
                xy=(t[trig_i], pred[trig_i]),
                xytext=(t[trig_i] + 10, pred[trig_i] + 18),
                bbox=dict(boxstyle="round,pad=0.35", fc="#fff5f5", ec="#d62728", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.4),
                fontsize=8.8, fontweight="bold", color="#b00020"
            )

        if stab_i is not None:
            e2e_s = events[stab_i].split("_")[1] if "_" in events[stab_i] else ""
            ax.axvline(t[stab_i], color="#2ca02c", linestyle="-.", linewidth=1.4)
            ax.scatter([t[stab_i]], [cur[stab_i]], color="#2ca02c", s=45, zorder=5)
            ax.annotate(
                f"Ổn định sau QoS (t = {t[stab_i]:.0f}s)\nMức hạ tải: {cur[stab_i]:.1f} Mbps | End-to-End: {e2e_s}",
                xy=(t[stab_i], cur[stab_i]),
                xytext=(t[stab_i] + 10, 260),
                bbox=dict(boxstyle="round,pad=0.35", fc="#f2fff2", ec="#2ca02c", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.4),
                fontsize=8.8, fontweight="bold", color="#1b5e20"
            )

        ax.set_title(f"Timeline dự báo sớm (+6s), kích hoạt Neutron API và ổn định lưu lượng (Lần #{rid})",
                     fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Thời gian (giây)", fontsize=11)
        ax.set_ylabel("Thông lượng mạng (Mbps)", fontsize=11)
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9.5)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out2 = os.path.join(out_dir, f"fig2_aiops_timeline_run{rid}_vi.png")
        plt.savefig(out2, dpi=300)
        plt.close()
        print("Da xuat:", out2)

    # 3. HINH 3: Xuat bieu do doi chieu mo hinh cho ca 3 tap Test doc lap (co noi truc tung chong de legend)
    if os.path.exists(test_cmp_csv):
        all_t = load_csv(test_cmp_csv)
        test_names = [
            ("test_01_ramp_unseen", "Kịch bản leo dốc độc lập (test_01_ramp_unseen)"),
            ("test_02_step_unseen", "Kịch bản biến thiên bậc thang độc lập (test_02_step_unseen)"),
            ("test_03_burst_ramp", "Kịch bản xung kết hợp leo dốc (test_03_burst_ramp)"),
        ]
        for rname, title_vi in test_names:
            sub = [r for r in all_t if r["run_name"] == rname]
            if not sub:
                continue
            idx = np.arange(len(sub)) * 2.0
            act = [float(r["actual_plus6s_mbps"]) for r in sub]
            lstm = [float(r["lstm_pred_mbps"]) for r in sub]
            pers = [float(r["persistence_pred_mbps"]) for r in sub]
            ma8 = [float(r["ma8_pred_mbps"]) for r in sub]

            fig, ax = plt.subplots(figsize=(10.5, 4.9))
            ax.plot(idx, act, label="Thực tế sau +6s (Ground Truth)", color="black", linewidth=2.2)
            ax.plot(idx, lstm, label="LSTM (+6s)", color="#1f77b4", linewidth=1.9)
            ax.plot(idx, pers, label="Persistence (Baseline)", color="#ff7f0e", linestyle="--", linewidth=1.5)
            ax.plot(idx, ma8, label="Moving Average (MA-8)", color="#2ca02c", linestyle=":", linewidth=1.6)
            ax.axhline(450, color="#d62728", linestyle="-.", linewidth=1.0, alpha=0.7, label="Ngưỡng cảnh báo 450 Mbps")

            ax.set_title(f"Đối chiếu dự báo +6s: {title_vi}", fontsize=12, fontweight="bold", pad=10)
            ax.set_xlabel("Thời gian (giây)", fontsize=11)
            ax.set_ylabel("Thông lượng mạng (Mbps)", fontsize=11)
            if rname == "test_02_step_unseen":
                ax.set_ylim(-25, max(max(act), max(lstm)) * 1.28)
                ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=8.5)
            else:
                ax.set_ylim(-25, max(max(act), max(lstm)) * 1.12)
                ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9.0)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            out3 = os.path.join(out_dir, f"fig3_model_{rname}_vi.png")
            plt.savefig(out3, dpi=300)
            plt.close()
            print("Da xuat:", out3)

if __name__ == "__main__":
    main()
